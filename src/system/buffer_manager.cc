#include "buffer_manager.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "macros/aligned_alloc.h"
#include "misc/procedure_memory.h"
#include "misc/fatal_error.h"
#include "query/query_context.h"
#include "system/file_manager.h"
#include "system/tensor_manager.h"

// memory for the object
static typename std::aligned_storage<sizeof(BufferManager), alignof(BufferManager)>::type buffer_manager_buf;

// global object
BufferManager& buffer_manager = reinterpret_cast<BufferManager&>(buffer_manager_buf);

namespace {

// A disk that keeps failing fails every frame search that meets a committed
// page, so the warning is given at most this often. The limit is one for the
// whole buffer, not one per page or error: for this long after a warning, a
// failed write of any page, with any error, is only counted, and the next
// warning gives the count.
constexpr std::chrono::seconds WRITE_FAILURE_WARNING_INTERVAL(60);

// How long stopping for want of frames waits for a write of the flush to end.
// A write of one page takes far less even on a busy disk.
constexpr std::chrono::seconds FLUSH_WRITE_WAIT(5);

} // namespace

BufferManager::BufferManager(
    uint64_t vpage_buffer_pool_size,
    uint64_t ppage_buffer_pool_size_per_worker,
    uint64_t workers
) :
    vp_pool(new Page[vpage_buffer_pool_size]),
    vp_data(reinterpret_cast<char*>(MDB_ALIGNED_ALLOC(vpage_buffer_pool_size * Page::SIZE))),
    vp_pool_size(vpage_buffer_pool_size),
    pp_pool(new PPage[ppage_buffer_pool_size_per_worker * workers]),
    pp_data(
        reinterpret_cast<char*>(MDB_ALIGNED_ALLOC(ppage_buffer_pool_size_per_worker * workers * PPage::SIZE))
    ),
    pp_pool_size(ppage_buffer_pool_size_per_worker)
{
    if (vp_data == nullptr || vp_pool == nullptr) {
        FATAL_ERROR(
            "Could not allocate versioned page buffers ( ",
            vpage_buffer_pool_size * sizeof(Page),
            "Bytes), try using a smaller size"
        );
    }

    if (pp_data == nullptr || pp_pool == nullptr) {
        FATAL_ERROR(
            "Could not allocate private page buffers ( ",
            ppage_buffer_pool_size_per_worker * workers * sizeof(PPage),
            "Bytes), try using a smaller size"
        );
    }

    ProcedureMemory::register_pool("versioned", vp_data, vpage_buffer_pool_size * Page::SIZE);
    ProcedureMemory::register_pool(
        "private", pp_data, ppage_buffer_pool_size_per_worker * workers * PPage::SIZE);

    for (uint64_t i = 0; i < vp_pool_size; i++) {
        vp_pool[i].set_bytes(&vp_data[i * Page::SIZE]);
    }

    for (uint64_t i = 0; i < pp_pool_size * workers; i++) {
        pp_pool[i].set_bytes(&pp_data[i * PPage::SIZE]);
    }

    pp_map.resize(workers);
    pp_clocks.resize(workers);
    tmp_info.resize(workers);

    vp_map.reserve(vpage_buffer_pool_size);
}

BufferManager::~BufferManager()
{
    // Every query has ended: write what the periodic flush did not reach. A
    // page whose write fails goes back to the end of the queue, so this stops
    // trying once every page left has failed since the last one written.
    uint64_t failed_in_a_row = 0;
    std::string first_error;
    while (true) {
        try {
            if (!try_flush_page()) {
                break;
            }
            failed_in_a_row = 0;
        } catch (const std::exception& e) {
            if (first_error.empty()) {
                first_error = e.what();
            }
            std::lock_guard<std::mutex> lck(pending_write_mutex);
            if (++failed_in_a_row > pending_writes.size()) {
                std::cerr << "\x1B[0;31m" << pending_writes.size()
                          << " committed pages could not be written to their files and are lost. " << first_error
                          << "\n\x1B[0m";
                break;
            }
        }
    }

    delete[] (vp_pool);
    delete[] (pp_pool);
    MDB_ALIGNED_FREE(vp_data);
    MDB_ALIGNED_FREE(pp_data);
}

void BufferManager::init(
    uint64_t versioned_page_buffer_size_in_bytes,
    uint64_t private_page_buffer_pool_size_per_worker_in_bytes,
    uint64_t workers
)
{
    // placement new
    new (&buffer_manager) BufferManager(
        versioned_page_buffer_size_in_bytes / Page::SIZE,
        private_page_buffer_pool_size_per_worker_in_bytes / PPage::SIZE,
        workers
    );
}

bool BufferManager::version_in_use(uint64_t from, uint64_t until)
{
    std::lock_guard<std::mutex> lck(running_version_count_mutex);
    auto it = running_version_count.lower_bound(from);
    return it != running_version_count.end() && it->first < until;
}

// We assume this executes on one thread at a time, controlled by vp_mutex.
// Holding vp_mutex also means that meanwhile no version chain changes and no
// frame without pins gets pinned, queued or written.
Page& BufferManager::get_vpage_available()
{
    // Error of the last committed page this call could not write, if any.
    std::string write_error;

    // Frames whose committed page this call could not write: the later
    // sweeps skip them instead of writing them again under vp_mutex. Sized
    // on the first failure.
    std::vector<bool> write_failed;

    // The first sweep may do nothing but spend second chances, the second
    // finds any frame that only a second chance protected, and the third
    // looks once more at frames whose pins were dropped in the meantime.
    for (uint64_t step = 0; step < 3 * vp_pool_size; step++) {
        vp_clock++;
        vp_clock = vp_clock < vp_pool_size ? vp_clock : 0;

        auto& page = vp_pool[vp_clock];

        // Whoever pinned the frame reads or edits it until the unpin, whether
        // the frame is clean or dirty.
        if (page.pins != 0) {
            continue;
        }
        if (page.second_chance) {
            page.second_chance = false;
            continue;
        }

        if (page.next_version != nullptr) {
            // An older version. A query reads the newest version at or below
            // its own, so this one is read while some running query is in
            // [this version, next version). A running write counts at its
            // start version, which falls in that range for the newest
            // committed version; so when nobody needs this frame its next
            // version is committed and replaces it on disk too, and the frame
            // is dropped without being written even if it waits in the queue.
            if (version_in_use(page.version_number, page.next_version->version_number)) {
                continue;
            }
            assert((!page.dirty || page.pending_write) && "an uncommitted change is always the newest version");
        } else if (page.prev_version != nullptr) {
            // The newest version, with older ones still in the buffer. Without
            // it, vp_map would lead later queries to an older version, and
            // the queue could later write that older version over this one.
            continue;
        } else if (page.dirty) {
            if (!page.pending_write) {
                // A change of a write that has not committed: it can still be
                // rolled back, so it can neither reach the file nor be dropped.
                continue;
            }
            // The only version of a committed page that the flush has not
            // reached yet. Its queue entry stays behind and is skipped.
            if (!write_failed.empty() && write_failed[vp_clock]) {
                continue;
            }
            try {
                file_manager.flush(page);
            } catch (const std::exception& e) {
                // The callers cannot take an exception, and the page is
                // not lost: it stays in its frame, committed and queued, and
                // the flush tries it again. Another frame has to do.
                if (write_failed.empty()) {
                    write_failed.resize(vp_pool_size);
                }
                write_failed[vp_clock] = true;
                warn_write_failure(e.what());
                write_error = e.what();
                continue;
            }
        }

        if (page.detached) {
            // Zeros read past the end of a file: nothing leads to the frame.
        } else if (page.prev_version != nullptr) {
            page.prev_version->next_version = page.next_version;
        } else if (page.page_id.file_id.id != FileId::UNASSIGNED) {
            // vp_map points to the oldest version in the buffer
            auto it = vp_map.find(page.page_id);
            assert(it != vp_map.end());
            if (page.next_version != nullptr) {
                it->second = page.next_version;
            } else {
                vp_map.erase(it);
            }
        }
        if (page.next_version != nullptr) {
            page.next_version->prev_version = page.prev_version;
        }

        page.prev_version = nullptr;
        page.next_version = nullptr;
        page.dirty = false;
        page.pending_write = false;
        page.detached = false;
        return page;
    }

    // Taking a pinned frame would hand a page to another query under the one
    // reading it, and taking an unwritten one would lose a change. Waiting is
    // no way out either: the callers hold vp_mutex and the queries holding
    // the pins need that lock to move on to their next page.
    stop_for_want_of_frames(write_error);
}

void BufferManager::warn_write_failure(const std::string& error)
{
    const auto now = std::chrono::steady_clock::now();
    if (write_failure_warned && now - last_write_failure_warning < WRITE_FAILURE_WARNING_INTERVAL) {
        unreported_write_failures++;
        return;
    }
    if (unreported_write_failures == 0) {
        WARN(error);
    } else {
        WARN(error, " (and ", unreported_write_failures, " more failed writes since the last warning)");
    }
    write_failure_warned = true;
    last_write_failure_warning = now;
    unreported_write_failures = 0;
}

PPage& BufferManager::get_ppage_available(uint_fast32_t thread_pos) noexcept
{
    auto& clock = pp_clocks[thread_pos];
    do {
        clock++;
        clock = clock < pp_pool_size ? clock : 0;

        // when pins == 0 the are no synchronization problems with pins and usage
        auto& page = pp_pool[(thread_pos * pp_pool_size) + clock];
        if (page.pins == 0) {
            if (!page.second_chance) {
                return page;
            } else {
                page.second_chance = false;
            }
        }
    } while (true);
}

// use query_context result_version if it exists, otherwise use start_version
Page& BufferManager::get_page_readonly(FileId file_id, uint64_t page_number) noexcept
{
    const PageId page_id(file_id, page_number);

    const uint64_t start_version = get_query_ctx().start_version;
    const uint64_t result_version = get_query_ctx().result_version;

    vp_mutex.lock();
    auto it = vp_map.find(page_id);

    if (it == vp_map.end()) {
        const bool past_the_end = page_id.page_number >= file_manager.count_pages(page_id.file_id);
        if (past_the_end && !query_may_write()) {
            // It reads as zeros. Taking it as an appended page, as a write
            // does, would make it a change of the running write or of the
            // next one: a commit would write a zero page into the file and
            // shift the pages appended after it, and a rollback would release
            // the frame while this query still holds it.
            auto& page = get_detached_zero_page(page_id);
            vp_mutex.unlock();
            return page;
        }

        auto& page = get_vpage_available();

        page.reassign(page_id);
        page.version_number = ON_DISK_VERSION;
        page.prev_version = nullptr;
        page.next_version = nullptr;
        vp_map.insert({ page_id, &page });

        if (past_the_end) {
            // appending a new page
            memset(page.bytes, 0, Page::SIZE);
            appended_pages[file_id.id]++;
            current_modifications.push_back(&page);
            page.dirty = true;
            if (result_version > start_version) {
                // A write appends it at its own version, as append_page()
                // does; a context outside any scope writes at version 0.
                page.version_number = result_version;
            }
        } else {
            file_manager.read_page(page_id, page.bytes);
        }

        vp_mutex.unlock();

        return page;
    } else {
        // page is the buffer, search the corresponding version
        Page* page = it->second;

        if (page->version_number > result_version && !query_may_write()) {
            // Even the oldest version in the buffer is newer than the query.
            // A page of the file keeps a version as old as any running query
            // that reads it (see ON_DISK_VERSION), so a write that began after
            // the query appended this page, and has committed or is still
            // running: at the query's version the page is past the end of its
            // file and reads as zeros.
            auto& zero_page = get_detached_zero_page(page_id);
            vp_mutex.unlock();
            return zero_page;
        }

        while (page->next_version != nullptr && page->next_version->version_number <= result_version) {
            page = page->next_version;
        }

        assert(page->version_number <= result_version);

        page->pin();
        vp_mutex.unlock();

        return *page;
    }
}

bool BufferManager::need_edit_version(const Page& page)
{
    // Only callers about to edit the page ask, and when the answer is no they
    // edit it in place without calling get_page_editable().
    assert_query_may_write();
    uint64_t result_version = get_query_ctx().result_version;
    return page.version_number != result_version;
}

bool BufferManager::query_may_write()
{
    const auto& ctx = get_query_ctx();
    return !ctx.in_version_scope || ctx.result_version > ctx.start_version;
}

void BufferManager::assert_query_may_write()
{
    // A query in a read-only scope has result_version == start_version, the
    // version of committed frames that readers hold and the flush may be
    // writing (and, at version 0, of every page read from its file), and
    // need_edit_version() would let it edit them in place.
    assert(query_may_write() && "a query that writes pages must run in an editable version scope");
}

Page& BufferManager::get_detached_zero_page(PageId page_id)
{
    auto& page = get_vpage_available();
    page.reassign(page_id); // this will pin the page
    page.version_number = ON_DISK_VERSION;
    page.detached = true;
    std::memset(page.bytes, 0, Page::SIZE);
    return page;
}

// use query_context result_version (creating it if not exists)
Page& BufferManager::get_page_editable(FileId file_id, uint64_t page_number) noexcept
{
    assert_query_may_write();
    const PageId page_id(file_id, page_number);

    uint64_t result_version = get_query_ctx().result_version;

    std::lock_guard<std::mutex> lck(vp_mutex);
    auto it = vp_map.find(page_id);

    if (it == vp_map.end()) {
        auto& new_page = get_vpage_available();
        new_page.reassign(page_id); // this will pin the page
        new_page.version_number = result_version;
        new_page.next_version = nullptr;
        new_page.dirty = true;

        if (page_id.page_number < file_manager.count_pages(page_id.file_id)) {
            auto& old_page = get_vpage_available();
            old_page.reassign_page_id(page_id);
            old_page.version_number = ON_DISK_VERSION;
            old_page.prev_version = nullptr;
            old_page.next_version = &new_page;

            new_page.prev_version = &old_page;

            vp_map.insert({ page_id, &old_page });
            file_manager.read_page(page_id, old_page.bytes);
            std::memcpy(new_page.bytes, old_page.bytes, Page::SIZE);
        } else {
            // appending new page
            vp_map.insert({ page_id, &new_page });
            new_page.prev_version = nullptr;
            std::memset(new_page.bytes, 0, Page::SIZE);
            appended_pages[file_id.id]++;
        }
        current_modifications.push_back(&new_page);

        return new_page;
    } else {
        // page is in the buffer, search the corresponding version
        Page* vpage_head = it->second;

        Page* vpage_tail = vpage_head;
        while (vpage_tail->next_version != nullptr) {
            vpage_tail = vpage_tail->next_version;
        }

        assert(vpage_tail->version_number <= result_version);

        vpage_head->pin();
        vpage_tail->pin();

        if (vpage_tail->version_number != result_version) {
            auto& new_page = get_vpage_available();

            vpage_head->unpin();
            vpage_tail->unpin();

            new_page.reassign(page_id);

            vpage_tail->next_version = &new_page;

            new_page.version_number = result_version;
            new_page.prev_version = vpage_tail;
            new_page.next_version = nullptr;
            new_page.dirty = true;

            current_modifications.push_back(&new_page);

            std::memcpy(new_page.bytes, vpage_tail->bytes, Page::SIZE);
            return new_page;
        } else {
            // vpage_tail is already pinned
            vpage_head->unpin();
            return *vpage_tail;
        }
    }
}

Page& BufferManager::append_page(FileId file_id)
{
    assert_query_may_write();
    uint64_t result_version = get_query_ctx().result_version;

    std::lock_guard<std::mutex> lck(vp_mutex);

    auto& new_page = get_vpage_available(); // need to have vp_mutex locked

    auto page_number = file_manager.count_pages(file_id) + appended_pages[file_id.id];
    appended_pages[file_id.id]++;

    PageId page_id(file_id, page_number);
    new_page.reassign(page_id);

    new_page.version_number = result_version;
    new_page.prev_version = nullptr;
    new_page.next_version = nullptr;

    std::memset(new_page.bytes, 0, Page::SIZE);

    new_page.dirty = true;

    vp_map.insert({ page_id, &new_page });

    current_modifications.push_back(&new_page);
    return new_page;
}

PPage& BufferManager::get_ppage(TmpFileId tmp_file_id, uint64_t page_number) /*noexcept*/
{
    const TmpPageId tmp_page_id(tmp_file_id.id, page_number);
    const auto worker = get_query_ctx().thread_info.worker_index;

    auto it = pp_map[worker].find(tmp_page_id);
    if (it == pp_map[worker].end()) {
        auto& page = get_ppage_available(worker);
        if (page.page_id.id != TmpPageId::UNASSIGNED_ID) {
            pp_map[worker].erase(page.page_id);

            auto& evicted_info = tmp_info[worker][page.page_id.id];

            // if file does not exists, create it
            if (evicted_info.fd == -1) {
                std::FILE* new_tmp_file = std::tmpfile();
                evicted_info.fd = fileno(new_tmp_file);

                if (evicted_info.fd == -1) {
                    throw std::runtime_error("Could not open tmp file");
                }
            }

            if (page.dirty) {
                // if real size is less than page_number, resize file
                if (evicted_info.real_size <= page.get_page_number()) {
                    auto write_res = ftruncate(evicted_info.fd, PPage::SIZE * (page.get_page_number() + 1));

                    if (write_res == -1) {
                        throw std::runtime_error("Could not truncate tmp file");
                    }
                    evicted_info.real_size = page.get_page_number() + 1;
                }

                file_manager.flush(evicted_info.fd, page);
            }
        }

        page.reassign(tmp_page_id);

        auto& new_info = tmp_info[worker][tmp_file_id.id];

        assert(new_info.logical_size >= new_info.real_size);
        if (page_number < new_info.real_size) {
            // read from disk as this is an existing page
            file_manager.read_tmp_page(new_info.fd, page_number, page.bytes);
        } else {
            // do not read from disk as this is a new page, just assign zeros
            memset(page.bytes, 0, PPage::SIZE);
            // Pages need not be created in order (the distinct hash numbers
            // its buckets by hash suffix), and a page created below the
            // highest one must not lower the size the file reaches once that
            // one is written out.
            new_info.logical_size = std::max<uint64_t>(new_info.logical_size, page_number + 1);
        }
        pp_map[worker].insert({ tmp_page_id, &page });
        return page;
    } else {
        it->second->pins++;
        return *it->second;
    }
}

TmpFileId BufferManager::get_tmp_file_id()
{
    auto worker = get_query_ctx().thread_info.worker_index;
    auto file_id = tmp_info[worker].size();
    tmp_info[worker].emplace_back();
    return TmpFileId(file_id);
}

void BufferManager::remove_tmp(TmpFileId tmp_file_id)
{
    assert(pp_pool != nullptr);
    auto worker = get_query_ctx().thread_info.worker_index;
    auto offset = pp_pool_size * worker;
    for (uint64_t i = 0; i < pp_pool_size; i++) {
        auto page_id = pp_pool[offset + i].page_id;
        if (page_id.id == tmp_file_id.id) {
            pp_map[worker].erase(page_id);
            pp_pool[offset + i].reset();
        }
    }

    // close file if it was materialized
    auto fd = tmp_info[worker][tmp_file_id.id].fd;
    if (fd != -1) {
        tmp_info[worker][tmp_file_id.id].fd = -1;
        close(fd);
    }
}

BufferManager::VersionScope::VersionScope(uint64_t start_version, bool is_editable) :
    start_version(start_version),
    string_manager_original_end(string_manager.get_end()),
    tensor_manager_original_end(tensor_manager.get_end()),
    is_editable(is_editable)
{ }

BufferManager::VersionScope::~VersionScope()
{
    tmp_manager.reset_tmp_list();
    buffer_manager.terminate(*this);
}

std::unique_ptr<BufferManager::VersionScope> BufferManager::init_version_readonly()
{
    std::lock_guard<std::mutex> lck(running_version_count_mutex);
    auto ver = last_stable_version;
    running_version_count[ver]++;
    auto worker = get_query_ctx().thread_info.worker_index;
    tmp_info[worker].clear();
    return std::make_unique<BufferManager::VersionScope>(ver, false);
}

std::unique_ptr<BufferManager::VersionScope> BufferManager::init_version_editable()
{
    std::lock_guard<std::mutex> lck(running_version_count_mutex);
    auto ver = last_stable_version;
    // Writes run one at a time. A write still open from this version counts
    // ver + 1, the version it writes, and a second one would edit the same
    // frames and commit or roll back the first one's pages with its own.
    assert(running_version_count.find(ver + 1) == running_version_count.end()
           && "an editable version scope opened while another write is open");
    running_version_count[ver]++;
    running_version_count[ver + 1]++;
    auto worker = get_query_ctx().thread_info.worker_index;
    tmp_info[worker].clear();
    return std::make_unique<BufferManager::VersionScope>(ver, true);
}

bool BufferManager::version_not_being_used(uint64_t version_number)
{
    running_version_count_mutex.lock();
    const auto it = running_version_count.find(version_number);
    const bool version_not_used = it == running_version_count.end();
    running_version_count_mutex.unlock();
    return version_not_used;
}

bool BufferManager::is_editable(Page& page) const
{
    // Asked, like need_edit_version(), only by callers about to edit the page.
    assert_query_may_write();
    const uint64_t start_version = get_query_ctx().start_version;
    const uint64_t result_version = get_query_ctx().result_version;
    return page.version_number == result_version && result_version > start_version;
}

void BufferManager::terminate(const VersionScope& version_scope)
{
    // A write queues its frames or releases them below, and the clock and the
    // flush read that state of a frame under vp_mutex.
    std::unique_lock<std::mutex> vp_lck(vp_mutex, std::defer_lock);
    if (version_scope.is_editable) {
        vp_lck.lock();
    }
    std::lock_guard<std::mutex> lck(running_version_count_mutex);
    auto it1 = running_version_count.find(version_scope.start_version);
    assert(it1 != running_version_count.end());

    it1->second--;

    if (it1->second == 0) {
        running_version_count.erase(it1);
    }
    if (version_scope.is_editable) {
        auto it2 = running_version_count.find(version_scope.start_version + 1);
        assert(it2 != running_version_count.end());

        it2->second--;

        if (it2->second == 0) {
            running_version_count.erase(it2);
        }

        last_stable_version++;

        if (version_scope.commited) {
            std::lock_guard<std::mutex> pending_write_mutex_lck(pending_write_mutex);
            for (Page* page : current_modifications) {
                page->pending_write = true;
                pending_writes.push(page);
            }
            file_manager.update_appends(appended_pages);
        } else {
            string_manager.rollback(version_scope.string_manager_original_end);
            tensor_manager.rollback(version_scope.tensor_manager_original_end);
            for (Page* page : current_modifications) {
                if (auto prev_page = page->prev_version) {
                    prev_page->next_version = nullptr;
                } else {
                    // A page this write appended: the only version of its
                    // page, and the one vp_map points to. Clearing
                    // appended_pages below makes the next append take the
                    // same page number, and an entry left in vp_map would
                    // lead that page's readers to this frame, whatever page
                    // the clock gives it later.
                    auto it = vp_map.find(page->page_id);
                    if (it != vp_map.end() && it->second == page) {
                        vp_map.erase(it);
                    }
                }
                page->reset();
            }
        }
        appended_pages.clear();
        current_modifications.clear();
    }
}

bool BufferManager::try_flush_page()
{
    std::lock_guard<std::mutex> flush_lck(flush_mutex);
    Page* page;
    {
        std::lock_guard<std::mutex> vp_lck(vp_mutex);
        std::lock_guard<std::mutex> pending_write_mutex_lck(pending_write_mutex);
        if (pending_writes.empty()) {
            return false;
        }
        page = pending_writes.front();
        pending_writes.pop();

        if (!needs_write(*page)) {
            return true;
        }

        // The newest committed version (a running write may have a newer,
        // uncommitted one). The pin keeps the clock from reusing the frame
        // while it is written without holding vp_mutex.
        page->pin();
        flush_write_page = page;
        flush_write_running = true;
    }

    // Other queries may hold the page pinned too: a query that began after
    // the commit reads this version, and an index scan keeps its current leaf
    // pinned while it works on each row. It is written anyway, and that is
    // safe as long as there is one writer at a time in an editable scope,
    // committing before the next one opens. Then a committed version is never
    // edited in place: the next writer's result_version is newer, so
    // get_page_editable() hands it a copy, and the write only reads the
    // bytes, so the readers see no change. Waiting for their pins to drop
    // would instead leave a committed page out of the file for as long as any
    // scan holds it.
    try {
        file_manager.flush(*page);
    } catch (...) {
        flush_write_running = false;
        // The page is still committed and only in its frame: back at the end
        // of the queue, a later flush tries it again. A newer committed
        // version queued meanwhile goes first and makes it be skipped.
        std::lock_guard<std::mutex> vp_lck(vp_mutex);
        flush_write_page = nullptr;
        {
            std::lock_guard<std::mutex> pending_write_mutex_lck(pending_write_mutex);
            pending_writes.push(page);
        }
        page->unpin();
        throw;
    }
    flush_write_running = false;

    std::lock_guard<std::mutex> vp_lck(vp_mutex);
    flush_write_page = nullptr;
    page->dirty = false;
    page->pending_write = false;
    page->unpin();
    return true;
}

bool BufferManager::needs_write(Page& page)
{
    if (!page.pending_write) {
        // The clock wrote this version, or dropped it for a newer one,
        // before the flush got here; the frame may hold another page now.
        return false;
    }

    const Page* next = page.next_version;
    if (next != nullptr && !(next->dirty && !next->pending_write)) {
        // A newer committed version follows. It reaches the file through its
        // own entry, later in the queue, or through the clock.
        page.dirty = false;
        page.pending_write = false;
        return false;
    }
    return true;
}

void BufferManager::stop_for_want_of_frames(const std::string& write_error)
{
    // Said before writing anything: a write below may never return, as on a
    // disk that stopped answering.
    std::cerr << "\x1B[0;31m"
              << "No frame of the versioned page buffer can be reused: all " << vp_pool_size
              << " frames are pinned by running queries, hold changes of the running write, or hold versions that "
                 "running queries still read. Until it commits, a write holds about two frames for each page of a "
                 "file it changes and one for each page it appends, so it can change about half as many pages as "
                 "the buffer has frames, fewer while queries pin pages or read older versions. Use a larger "
                 "versioned buffer (--versioned-buffer).";
    if (!write_error.empty()) {
        std::cerr << " Committed pages could not be written to make room: " << write_error;
    }
    std::cerr << "\n\x1B[0m";
    std::cerr.flush();

    // A flush writing a page without vp_mutex ends that write on its own,
    // and then waits for vp_mutex, which this thread keeps until the end.
    // The wait is bounded: a write that never returns would keep this thread
    // here, and every query waiting for vp_mutex with it, instead of
    // stopping the process.
    const auto give_up = std::chrono::steady_clock::now() + FLUSH_WRITE_WAIT;
    while (flush_write_running && std::chrono::steady_clock::now() < give_up) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    // That write may still land, so no version of its page is written here:
    // an older version could land over a newer one.
    const Page* unfinished = flush_write_running ? flush_write_page : nullptr;

    // Committed pages whose bytes the files may not have yet: the one the
    // flush was writing, whose write may have failed, and those in the queue.
    // Without a log, a commit only partly written could not be repaired.
    std::vector<Page*> committed;
    if (flush_write_page != nullptr) {
        committed.push_back(flush_write_page);
    }
    {
        std::lock_guard<std::mutex> pending_write_mutex_lck(pending_write_mutex);
        while (!pending_writes.empty()) {
            committed.push_back(pending_writes.front());
            pending_writes.pop();
        }
    }
    uint64_t written = 0;
    uint64_t lost = 0;
    std::string first_failure;
    for (Page* page : committed) {
        if (!needs_write(*page)) {
            continue;
        }
        if (unfinished != nullptr && page->page_id == unfinished->page_id) {
            continue;
        }
        try {
            file_manager.flush(*page);
            page->dirty = false;
            page->pending_write = false;
            written++;
        } catch (const std::exception& e) {
            if (lost++ == 0) {
                first_failure = e.what();
            }
        }
    }

    std::cerr << "\x1B[0;31m"
              << "Stopping after writing " << written << " committed pages to their files";
    if (lost != 0) {
        std::cerr << "; " << lost << " could not be written and are lost: " << first_failure;
    }
    if (unfinished != nullptr) {
        std::cerr << "; the flush did not finish writing page " << unfinished->page_id.page_number << " of file "
                  << file_manager.file_name(unfinished->page_id.file_id) << " within "
                  << FLUSH_WRITE_WAIT.count() << " seconds, so that page may lack its last committed version";
    }
    std::cerr << ". The changes of the write that had not committed are not written.\n\x1B[0m";
    std::cerr.flush();
    std::cout.flush();

    // Not std::exit: the other threads keep running queries, and static
    // destructors would run under them.
    std::_Exit(EXIT_FAILURE);
}

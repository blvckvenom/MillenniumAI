#include "file_manager.h"

#include <fcntl.h>
#include <sys/stat.h>

#include <cerrno>
#include <cstring>
#include <type_traits>

#include "storage/file_id.h"
#include "storage/filesystem.h"

using namespace std;

// memory for the object
static typename std::aligned_storage<sizeof(FileManager), alignof(FileManager)>::type file_manager_buf;
// global object
FileManager& file_manager = reinterpret_cast<FileManager&>(file_manager_buf);

FileManager::FileManager(const std::string& db_folder) :
    db_folder(db_folder)
{
    if (Filesystem::exists(db_folder)) {
        if (!Filesystem::is_directory(db_folder)) {
            throw std::invalid_argument(
                "Cannot create database directory: \"" + db_folder
                + "\", a file with that name already exists."
            );
        }
    } else {
        Filesystem::create_directories(db_folder);
    }
}

void FileManager::init(const std::string& db_folder)
{
    new (&file_manager) FileManager(db_folder); // placement new
}

void FileManager::flush(const Page& page) const
{
    // pwrite and not lseek plus write: the periodic flush and a worker that
    // needs a frame can write pages of the same file at the same time, and
    // with a shared file offset one write could land at the other's position.
    auto fd = page.page_id.file_id.id;
    auto write_res = pwrite(fd, page.get_bytes(), Page::SIZE, page.page_id.page_number * Page::SIZE);
    if (write_res != static_cast<ssize_t>(Page::SIZE)) {
        const std::string reason = write_res == -1 ? std::strerror(errno) : "the write was cut short";
        throw std::runtime_error(
            "Could not write page " + std::to_string(page.page_id.page_number) + " of file "
            + file_name(page.page_id.file_id) + ": " + reason
        );
    }
}

void FileManager::flush(int fd, PPage& page) const
{
    auto write_res = pwrite(fd, page.get_bytes(), PPage::SIZE, page.page_id.page_number * PPage::SIZE);
    if (write_res == -1) {
        throw std::runtime_error("Could not write into tmp file when flushing page");
    }
    page.dirty = false;
}

void FileManager::read_tmp_page(int fd, uint64_t page_number, char* bytes) const
{
    // reading existing file page
    auto read_res = pread(fd, bytes, PPage::SIZE, page_number * PPage::SIZE);
    if (read_res == -1) {
        throw std::runtime_error("Could not read file page");
    }
}

void FileManager::read_page(PageId page_id, char* bytes) const
{
    auto fd = page_id.file_id.id;

    auto read_res = pread(fd, bytes, Page::SIZE, page_id.page_number * Page::SIZE);
    if (read_res != Page::SIZE) {
        for (auto&& [filename, file_id] : filename2file_id) {
            if (page_id.file_id == file_id) {
                auto msg = "Could not read file " + filename + " at page "
                         + std::to_string(page_id.page_number);
                throw std::runtime_error(msg);
            }
        }
        throw std::runtime_error("unrecognized file id");
    }
}

uint32_t FileManager::count_pages(FileId file_id) const
{
    auto it = fid2pages.find(file_id);
    return it == fid2pages.end() ? 0 : it->second;
}

std::string FileManager::file_name(FileId file_id) const
{
    std::lock_guard<std::mutex> guard(maps_mutex);
    for (auto&& [filename, id] : filename2file_id) {
        if (id == file_id) {
            return get_file_path(filename);
        }
    }
    return "with descriptor " + std::to_string(file_id.id);
}

void FileManager::update_appends(const std::map<FileId, unsigned>& appended_pages)
{
    for (auto&& [k, v] : appended_pages) {
        fid2pages[k] += v;
    }
}

FileId FileManager::get_file_id(const string& filename)
{
    // Thread-safe lookup. The mutex protects the two maps;
    // the open()/lseek() syscalls run outside the critical section so
    // concurrent callers (e.g. ProjectionStorage::open_all_bplustree_readers_
    // with MDB_PROJECTION_PARALLEL_READERS=1) can overlap their kernel
    // metadata work. This is a strict improvement: callers were
    // single-threaded before this lock was added, so its cost is negligible.
    {
        std::lock_guard<std::mutex> guard(maps_mutex);
        auto search = filename2file_id.find(filename);
        if (search != filename2file_id.end()) {
            return search->second;
        }
    }

    const auto file_path = get_file_path(filename);

    auto fd = open(file_path.c_str(), O_RDWR | O_CREAT, S_IRUSR | S_IWUSR | S_IRGRP | S_IWGRP | S_IROTH);
    if (fd == -1) {
        throw std::runtime_error("Could not open file " + file_path);
    }
    uint32_t page_count = lseek(fd, 0, SEEK_END) / Page::SIZE;

    {
        std::lock_guard<std::mutex> guard(maps_mutex);
        // Re-check: another thread may have raced ahead and inserted the
        // same filename while our open() was in flight. If so, close our
        // duplicate descriptor and return the existing id.
        auto search = filename2file_id.find(filename);
        if (search != filename2file_id.end()) {
            ::close(fd);
            return search->second;
        }
        const auto res = FileId(fd);
        filename2file_id.insert({ filename, res });
        fid2pages.insert({ res, page_count });
        return res;
    }
}

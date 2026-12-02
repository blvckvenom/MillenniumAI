#include "tmp_lists.h"

#include <algorithm>
#include <cstring>
#include <type_traits>

#include "query/exceptions.h"
#include "storage/index/lists/list_offset.h"
#include "storage/page/private_page.h"
#include "system/buffer_manager.h"

// Lists are copied to and from the pages as raw bytes.
static_assert(std::is_trivially_copyable_v<ObjectId>);

TmpLists::TmpLists() :
    file_id(buffer_manager.get_tmp_file_id())
{ }

TmpLists::~TmpLists()
{
    buffer_manager.remove_tmp(file_id);
}

uint32_t TmpLists::get_file_id()
{
    return file_id.id;
}

bool tmp_list_fits(uint64_t offset, uint64_t size)
{
    // A list takes its size field, a uint64_t, and then its elements. The bounds
    // are written as differences, so that no sum can wrap around.
    if (offset > LIST_OFFSET_MASK || LIST_OFFSET_MASK - offset < sizeof(uint64_t)) {
        return false;
    }
    return size <= (LIST_OFFSET_MASK - offset - sizeof(uint64_t)) / sizeof(ObjectId);
}

uint64_t TmpLists::insert(const std::vector<ObjectId>& list)
{
    const uint64_t offset = end;
    const uint64_t size = list.size();
    if (!tmp_list_fits(offset, size)) {
        throw LogicException("temporary list ends beyond the offset bits of an ObjectId");
    }
    write(reinterpret_cast<const char*>(&size), sizeof(size));
    write(reinterpret_cast<const char*>(list.data()), size * sizeof(ObjectId));
    return offset;
}

void TmpLists::get(std::vector<ObjectId>& out, uint64_t offset)
{
    // The offset comes from the caller and the size from the data, so both are
    // checked against the bytes written before anything is allocated or copied.
    if (offset > end || end - offset < sizeof(uint64_t)) {
        throw LogicException("temporary list offset lies outside the written data");
    }
    uint64_t size;
    read(offset, reinterpret_cast<char*>(&size), sizeof(size));
    if (size > (end - offset - sizeof(size)) / sizeof(ObjectId)) {
        throw LogicException("temporary list size exceeds the written data");
    }

    const auto first = out.size();
    out.resize(first + size);
    read(offset + sizeof(size), reinterpret_cast<char*>(out.data() + first), size * sizeof(ObjectId));
}

void TmpLists::write(const char* bytes, uint64_t count)
{
    while (count > 0) {
        const uint64_t page_offset = end % PPage::SIZE;
        const uint64_t chunk = std::min<uint64_t>(count, PPage::SIZE - page_offset);

        PPage& page = buffer_manager.get_ppage(file_id, end / PPage::SIZE);
        memcpy(page.get_bytes() + page_offset, bytes, chunk);
        page.make_dirty();
        buffer_manager.unpin(page);

        bytes += chunk;
        count -= chunk;
        end += chunk;
    }
}

void TmpLists::read(uint64_t offset, char* bytes, uint64_t count)
{
    while (count > 0) {
        const uint64_t page_offset = offset % PPage::SIZE;
        const uint64_t chunk = std::min<uint64_t>(count, PPage::SIZE - page_offset);

        PPage& page = buffer_manager.get_ppage(file_id, offset / PPage::SIZE);
        memcpy(bytes, page.get_bytes() + page_offset, chunk);
        buffer_manager.unpin(page);

        bytes += chunk;
        count -= chunk;
        offset += chunk;
    }
}

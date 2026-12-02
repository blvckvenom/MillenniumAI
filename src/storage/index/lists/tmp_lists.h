#pragma once

#include <cstdint>
#include <vector>

#include "graph_models/object_id.h"
#include "storage/file_id.h"

// Whether a list of size elements that starts at offset ends no later than
// LIST_OFFSET_MASK, the largest offset an ObjectId holds.
bool tmp_list_fits(uint64_t offset, uint64_t size);

// The lists one query builds, such as list literals, COLLECT and paths, kept
// in a temporary file of its worker. A list is its size, a uint64_t, followed
// by its elements, stored as one run of bytes that goes on in the next page
// where a page ends, so a list of any size is kept whole.
class TmpLists {
public:
    TmpLists();

    TmpLists(const TmpLists&) = delete;

    ~TmpLists();

    // returns the offset
    uint64_t insert(const std::vector<ObjectId>& list);

    // appends the list stored at offset to out
    void get(std::vector<ObjectId>& out, uint64_t offset);

    uint32_t get_file_id();

private:
    TmpFileId file_id;

    // offset of the next list, which is the number of bytes stored so far
    uint64_t end = 0;

    void write(const char* bytes, uint64_t count);

    void read(uint64_t offset, char* bytes, uint64_t count);
};

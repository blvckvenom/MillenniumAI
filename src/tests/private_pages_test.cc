#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>

#include "storage/page/private_page.h"
#include "system/buffer_manager.h"
#include "system/system.h"

namespace fs = std::filesystem;

namespace {

constexpr uint64_t MIB = 1024 * 1024;

// Private pages each worker can hold, few enough that a test fills them all.
constexpr uint64_t FRAMES = 16;

class PrivatePagesTest : public ::testing::Test {
protected:
    const fs::path db = fs::temp_directory_path() / "mdb_private_pages_test";

    void SetUp() override
    {
        fs::remove_all(db);
        fs::create_directories(db);
    }

    void TearDown() override
    {
        fs::remove_all(db);
    }
};

void write_page(TmpFileId file, uint64_t page_number, char byte)
{
    auto& page = buffer_manager.get_ppage(file, page_number);
    page.get_bytes()[0] = byte;
    page.make_dirty();
    buffer_manager.unpin(page);
}

char read_page(TmpFileId file, uint64_t page_number)
{
    auto& page = buffer_manager.get_ppage(file, page_number);
    const char byte = page.get_bytes()[0];
    buffer_manager.unpin(page);
    return byte;
}

} // namespace

// The distinct hash numbers its buckets by hash suffix, so a split can create
// page 3 of its temporary file after page 300. Once page 300 was written out
// the file held 301 pages while the highest page created was taken to be 3,
// and the next page asked of that file failed the check of its size.
TEST_F(PrivatePagesTest, PagesCreatedOutOfOrderSurviveEviction)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, FRAMES * PPage::SIZE, 8 * MIB, 8 * MIB, 1);
    const auto file = buffer_manager.get_tmp_file_id();
    write_page(file, 300, 'a');
    write_page(file, 3, 'b');

    // Pages of another file take every frame twice over, past the second
    // chance each frame gets, so both pages above are written out.
    const auto other = buffer_manager.get_tmp_file_id();
    for (uint64_t i = 0; i < 2 * FRAMES; i++) {
        write_page(other, i, 'c');
    }

    EXPECT_EQ(read_page(file, 300), 'a');
    EXPECT_EQ(read_page(file, 3), 'b');
    // A page never created reads as zeros.
    EXPECT_EQ(read_page(file, 200), '\0');

    buffer_manager.remove_tmp(other);
    buffer_manager.remove_tmp(file);
}

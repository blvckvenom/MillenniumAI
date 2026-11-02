#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace mdb::gnn {

/**
 * @brief Two .npy files, node ids and embeddings, sized up front and filled
 *        by row with pwrite.
 *
 * The ids file holds uint64 [rows] and the embeddings file float32
 * [rows, dim]. Rows can arrive in any order, and from several threads at
 * once since each put() writes its own byte range, and the files hold the
 * same bytes whatever the order was. A row never put stays zero.
 */
class WrittenExport {
public:
    /**
     * @brief Create (or truncate) @p ids_name and @p embeddings_name in
     *        @p dir, creating @p dir if needed, with their NPY 1.0 headers.
     *
     * @throws std::runtime_error when a file cannot be created or sized.
     */
    WrittenExport(const std::filesystem::path& dir,
                  const std::string&           ids_name,
                  const std::string&           embeddings_name,
                  uint64_t                     rows,
                  uint64_t                     dim);

    ~WrittenExport();

    WrittenExport(const WrittenExport&) = delete;
    WrittenExport& operator=(const WrittenExport&) = delete;

    /**
     * @brief Write row @p row: the id @p node_value and the @p dim floats at
     *        @p emb.
     *
     * @throws std::out_of_range when @p row is not below the row count.
     */
    void put(uint64_t row, uint64_t node_value, const float* emb);

    /// fsync both files; the data is on disk once this returns.
    void finish();

private:
    // The NPY 1.0 layout: magic, version, a little-endian uint16 header
    // length, and a header dict padded with spaces and ended by a newline so
    // that the data starts on a multiple of 64 bytes.
    static int open_(const std::filesystem::path& path, const std::string& descr,
                     const std::string& shape, uint64_t data_bytes, uint64_t& data_off);

    static void write_all_(int fd, const void* data, size_t n, uint64_t off);

    uint64_t rows_;
    uint64_t dim_;
    int      ids_fd_ = -1;
    int      emb_fd_ = -1;
    uint64_t ids_off_ = 0;
    uint64_t emb_off_ = 0;
};

} // namespace mdb::gnn

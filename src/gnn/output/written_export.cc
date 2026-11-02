#include "gnn/output/written_export.h"

#include <stdexcept>

#include <fcntl.h>
#include <unistd.h>

namespace mdb::gnn {

WrittenExport::WrittenExport(const std::filesystem::path& dir,
                             const std::string&           ids_name,
                             const std::string&           embeddings_name,
                             uint64_t                     rows,
                             uint64_t                     dim)
    : rows_(rows), dim_(dim)
{
    std::filesystem::create_directories(dir);
    ids_fd_ = open_(dir / ids_name, "<u8", "(" + std::to_string(rows) + ",)",
                    rows * sizeof(uint64_t), ids_off_);
    try {
        emb_fd_ = open_(dir / embeddings_name, "<f4",
                        "(" + std::to_string(rows) + ", " + std::to_string(dim) + ")",
                        rows * dim * sizeof(float), emb_off_);
    } catch (...) {
        ::close(ids_fd_);
        throw;
    }
}

WrittenExport::~WrittenExport() {
    if (ids_fd_ >= 0) ::close(ids_fd_);
    if (emb_fd_ >= 0) ::close(emb_fd_);
}

void WrittenExport::put(uint64_t row, uint64_t node_value, const float* emb) {
    if (row >= rows_) {
        throw std::out_of_range("WrittenExport: row " + std::to_string(row)
                                + " past " + std::to_string(rows_));
    }
    write_all_(ids_fd_, &node_value, sizeof(uint64_t), ids_off_ + row * sizeof(uint64_t));
    write_all_(emb_fd_, emb, dim_ * sizeof(float), emb_off_ + row * dim_ * sizeof(float));
}

void WrittenExport::finish() {
    for (int fd : {ids_fd_, emb_fd_}) {
        if (::fsync(fd) != 0) {
            throw std::runtime_error("WrittenExport: fsync failed");
        }
    }
}

int WrittenExport::open_(const std::filesystem::path& path, const std::string& descr,
                         const std::string& shape, uint64_t data_bytes, uint64_t& data_off)
{
    std::string dict = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': "
                     + shape + ", }";
    const size_t pre = 10;
    size_t total = pre + dict.size() + 1;
    const size_t pad = (64 - total % 64) % 64;
    dict.append(pad, ' ');
    dict.push_back('\n');
    std::string header("\x93NUMPY\x01\x00", 8);
    const uint16_t hlen = static_cast<uint16_t>(dict.size());
    header.push_back(static_cast<char>(hlen & 0xFF));
    header.push_back(static_cast<char>(hlen >> 8));
    header += dict;
    data_off = header.size();

    const int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (fd < 0) {
        throw std::runtime_error("WrittenExport: cannot create " + path.string());
    }
    try {
        write_all_(fd, header.data(), header.size(), 0);
    } catch (...) {
        ::close(fd);
        throw;
    }
    if (::ftruncate(fd, static_cast<off_t>(data_off + data_bytes)) != 0) {
        ::close(fd);
        throw std::runtime_error("WrittenExport: cannot size " + path.string());
    }
    return fd;
}

void WrittenExport::write_all_(int fd, const void* data, size_t n, uint64_t off) {
    const char* p = static_cast<const char*>(data);
    while (n > 0) {
        const ssize_t w = ::pwrite(fd, p, n, static_cast<off_t>(off));
        if (w <= 0) {
            throw std::runtime_error("WrittenExport: pwrite failed");
        }
        p   += w;
        n   -= static_cast<size_t>(w);
        off += static_cast<uint64_t>(w);
    }
}

} // namespace mdb::gnn

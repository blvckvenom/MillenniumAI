#pragma once

#include <cstddef>

namespace GQL::Projection {

// Raises the soft RLIMIT_NOFILE to at least `needed` (capped by the hard
// limit), best effort, and returns whether `needed` descriptors are now
// allowed. The K-way merge opens one stream per run; two concurrent merges
// of a billion-record graph open about 1,200, above a stock 1,024 soft limit.
bool ensure_open_file_limit(std::size_t needed);

}  // namespace GQL::Projection

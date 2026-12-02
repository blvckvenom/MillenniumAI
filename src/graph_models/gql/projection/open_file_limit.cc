#include "graph_models/gql/projection/open_file_limit.h"

#include <sys/resource.h>

namespace GQL::Projection {

bool ensure_open_file_limit(std::size_t needed) {
    struct rlimit rl {};
    if (::getrlimit(RLIMIT_NOFILE, &rl) != 0) return false;
    if (rl.rlim_cur == RLIM_INFINITY || rl.rlim_cur >= needed) return true;
    rlim_t want = static_cast<rlim_t>(needed);
    if (rl.rlim_max != RLIM_INFINITY && want > rl.rlim_max) want = rl.rlim_max;
    rl.rlim_cur = want;
    ::setrlimit(RLIMIT_NOFILE, &rl);   // best effort; re-read what we got
    ::getrlimit(RLIMIT_NOFILE, &rl);
    return rl.rlim_cur == RLIM_INFINITY || rl.rlim_cur >= needed;
}

}  // namespace GQL::Projection

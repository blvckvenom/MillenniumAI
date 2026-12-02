#pragma once

#include <cstdint>

// The offset of a temporary list is packed into the low 40 bits of the ObjectId
// that names it, and the file id sits above them. No list may end beyond these
// bits, so the mask is also the largest offset that can be stored.
constexpr uint64_t LIST_OFFSET_MASK = 0x0000'00FF'FFFF'FFFFUL;

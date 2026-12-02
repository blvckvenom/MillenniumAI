#pragma once

#include <charconv>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>

#include "query/exceptions.h"

// Conversions of the numbers a query writes. The grammars admit any number
// of digits, and the std::sto* functions throw std::out_of_range for a
// number their type cannot hold and std::invalid_argument for a text that
// is not one. Neither is a QueryException, so a session answers them as a
// fault of the server. A number the query cannot use is the client's error:
// these functions refuse it with a QueryException, answered with a 400,
// that names where the query wrote it.
namespace QueryNumbers {

// The refusal of `text`, written as `what` (a clause such as "LIMIT"), for
// not being a whole number from `min` to `max`.
inline QueryException refusal(const std::string& what, const std::string& text, std::string_view min, std::string_view max)
{
    return QueryException(
        what + " " + text + " is out of range: it must be a whole number from " + std::string(min) + " to "
        + std::string(max)
    );
}

// The value of `digits` in `base` when they are digits only, with no sign or
// space, and the value is at most `max`; otherwise nothing.
template<typename T>
std::optional<T> to_unsigned(std::string_view digits, T max = std::numeric_limits<T>::max(), int base = 10)
{
    static_assert(std::is_unsigned_v<T>, "to_unsigned converts to unsigned types only");
    T value = 0;
    const char* const end = digits.data() + digits.size();
    const auto [ptr, ec] = std::from_chars(digits.data(), end, value, base);
    if (ec != std::errc() || ptr != end || value > max) {
        return std::nullopt;
    }
    return value;
}

// The value of the decimal `text`, written as `what`, refused with a
// QueryException unless it is a whole number from 0 to `max`.
template<typename T>
T parse_unsigned(const std::string& text, const std::string& what, T max = std::numeric_limits<T>::max())
{
    if (const auto value = to_unsigned<T>(text, max)) {
        return *value;
    }
    throw refusal(what, text, "0", std::to_string(max));
}

// The value of the decimal `text`, written as `what`, with an optional sign,
// refused with a QueryException unless it fits an int64_t.
inline int64_t parse_int64(const std::string& text, const std::string& what)
{
    std::string_view digits = text;
    if (!digits.empty() && digits.front() == '+') {
        // from_chars takes a minus sign only.
        digits.remove_prefix(1);
    }
    int64_t value = 0;
    const char* const end = digits.data() + digits.size();
    const auto [ptr, ec] = std::from_chars(digits.data(), end, value);
    if (ec != std::errc() || ptr != end) {
        throw refusal(
            what,
            text,
            std::to_string(std::numeric_limits<int64_t>::min()),
            std::to_string(std::numeric_limits<int64_t>::max())
        );
    }
    return value;
}

} // namespace QueryNumbers

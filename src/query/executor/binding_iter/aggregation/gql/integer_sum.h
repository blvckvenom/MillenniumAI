#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <string>

#include "graph_models/common/datatypes/decimal.h"
#include "graph_models/gql/conversions.h"

namespace GQL {

// The exact sum of the stored integers that SUM and AVG add. Each one has 56 bits,
// so a 128-bit total cannot overflow before 2^71 rows, and the total does not
// depend on the order of the rows.
__extension__ using IntegerSum = __int128;

// Decimal arithmetic keeps 18 significant digits: its sum divides the significand
// by ten from 10^18 on, and adds two significands without checking for overflow, so
// two values of 19 digits can wrap. A Decimal that SUM or AVG builds stays within 18.
constexpr size_t EXACT_DECIMAL_DIGITS = 18;

// Sets result to the total as a Decimal and returns true, unless the total needs
// more significant digits than Decimal arithmetic keeps exactly. Trailing zeros go
// into the exponent, so they do not count.
inline bool to_exact_decimal(IntegerSum total, Decimal& result)
{
    __extension__ using Magnitude = unsigned __int128;
    Magnitude magnitude = total < 0 ? Magnitude(0) - Magnitude(total) : Magnitude(total);
    std::string digits;
    do {
        digits.insert(digits.begin(), static_cast<char>('0' + static_cast<int>(magnitude % 10)));
        magnitude /= 10;
    } while (magnitude != 0);
    const auto last_nonzero = digits.find_last_not_of('0');
    const size_t significant = last_nonzero == std::string::npos ? 0 : last_nonzero + 1;
    if (significant > EXACT_DECIMAL_DIGITS) {
        return false;
    }

    bool error;
    Decimal decimal((total < 0 ? "-" : "") + digits, &error);
    if (error) {
        return false;
    }
    result = decimal;
    return true;
}

// A total within the 56 bits of a stored integer stays an integer, a wider one is
// its exact Decimal, and one with more than 18 significant digits has no value,
// never a rounded one.
inline ObjectId pack_integer_sum(IntegerSum total)
{
    if (total >= -Conversions::INTEGER_MAX && total <= Conversions::INTEGER_MAX) {
        return Conversions::pack_int(static_cast<int64_t>(total));
    }
    Decimal decimal;
    if (!to_exact_decimal(total, decimal)) {
        return ObjectId::get_null();
    }
    return Conversions::pack_decimal(decimal);
}

// The mean of the rows whose exact total is total. A mean of stored integers is
// within their range, so the quotient fits an int64_t and is exact. Decimal division
// carries a fraction only while the dividend is below 10^17, and from there on it
// truncates to an integer, so a total that large gives the quotient plus the
// remainder over count instead. A smaller total keeps the division AVG always used.
inline Decimal integer_mean(IntegerSum total, int64_t count)
{
    assert(count > 0);
    const auto quotient = static_cast<int64_t>(total / count);
    const auto remainder = static_cast<int64_t>(total % count);
    if (remainder == 0) {
        // Optimization to avoid expensive Decimal divide
        return Decimal(quotient);
    }
    constexpr IntegerSum DIVISION_WITHOUT_FRACTION = 100'000'000'000'000'000; // 10^17
    if (total > -DIVISION_WITHOUT_FRACTION && total < DIVISION_WITHOUT_FRACTION) {
        return Decimal(static_cast<int64_t>(total)) / Decimal(count);
    }
    return Decimal(quotient) + Decimal(remainder) / Decimal(count);
}

} // namespace GQL

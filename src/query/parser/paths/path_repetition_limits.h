#pragma once

#include <cstdint>
#include <string>

#include "query/exceptions.h"
#include "query/parser/grammar/query_numbers.h"
#include "query/parser/paths/path_alternatives.h"
#include "query/parser/paths/path_kleene_plus.h"
#include "query/parser/paths/path_kleene_star.h"
#include "query/parser/paths/path_optional.h"
#include "query/parser/paths/path_sequence.h"
#include "query/parser/paths/regular_path_expr.h"

// Limits on the repetition counts of SPARQL and MQL paths, such as p{3} or
// p{1,4}. The parsers expand a count into that many copies of the repeated
// path while they build the plan, before the timeout of the query applies,
// so a large count or a nesting such as ((p{30}){30}){30}, 27,000 copies,
// held a worker for as long as the copying took and took as much memory.
namespace PathRepetitionLimits {

// The largest count a repetition may write, in any of its forms.
inline constexpr unsigned MAX_COUNT = 100;

// How many path steps the repetitions of one query may produce in all.
inline constexpr uint64_t MAX_EXPANDED_STEPS = 1000;

// The value of a repetition count `text`, written as `what`, refused with a
// QueryException that names the limit when it is over MAX_COUNT.
inline unsigned parse_count(const std::string& text, const std::string& what)
{
    return QueryNumbers::parse_unsigned<unsigned>(text, what, MAX_COUNT);
}

// Refuses {min,max} with min greater than max, which no number of steps
// satisfies, with a QueryException: expanded as written, min copies and no
// optional ones, it would silently mean {min}.
inline void check_range(unsigned min, unsigned max)
{
    if (min > max) {
        throw QuerySemanticException(
            "the minimum " + std::to_string(min) + " of a path repetition is greater than its maximum "
            + std::to_string(max)
        );
    }
}

// The number of nodes of `path`: the steps it names and the operators that
// combine them. Copying the path costs as much.
inline uint64_t size(const RegularPathExpr& path)
{
    switch (path.type()) {
    case PathType::PATH_SEQUENCE: {
        uint64_t total = 1;
        for (const auto& step : static_cast<const PathSequence&>(path).sequence) {
            total += size(*step);
        }
        return total;
    }
    case PathType::PATH_ALTERNATIVES: {
        uint64_t total = 1;
        for (const auto& alternative : static_cast<const PathAlternatives&>(path).alternatives) {
            total += size(*alternative);
        }
        return total;
    }
    case PathType::PATH_KLEENE_STAR:
        return 1 + size(*static_cast<const PathKleeneStar&>(path).path);
    case PathType::PATH_KLEENE_PLUS:
        return 1 + size(*static_cast<const PathKleenePlus&>(path).path);
    case PathType::PATH_OPTIONAL:
        return 1 + size(*static_cast<const PathOptional&>(path).path);
    case PathType::PATH_ATOM:
    case PathType::PATH_CHECK:
    case PathType::PATH_NEGATED_SET:
        return 1;
    }
    return 1;
}

// What the repetitions of one query have expanded so far. A parser charges
// each repetition before it makes the copies, so a query over the limit is
// refused before it takes the time and the memory.
class Budget {
public:
    // Charges `copies` copies of `path` that a repetition makes, or refuses
    // the query with a QueryException that names the limit when they would
    // take the steps of the query past MAX_EXPANDED_STEPS.
    void charge(const RegularPathExpr& path, uint64_t copies)
    {
        // No overflow: copies is at most MAX_COUNT + 1, and a path has no
        // more nodes than fit in memory.
        const uint64_t steps = size(path) * copies;
        if (steps > MAX_EXPANDED_STEPS - spent) {
            throw QueryException(
                "the path repetitions of this query would expand to more than "
                + std::to_string(MAX_EXPANDED_STEPS) + " path steps"
            );
        }
        spent += steps;
    }

    // Charges `steps` path steps made by copying paths in some other way, or
    // refuses the query as charge() does. The steps may come from paths the
    // query writes out by hand, so the refusal names the copies: `copied`
    // says what is copied and where to, as in "paths into the branches of
    // UNIONs".
    void charge_copies(uint64_t steps, const std::string& copied)
    {
        if (steps > MAX_EXPANDED_STEPS - spent) {
            throw QueryException(
                "copying " + copied + " would take this query past " + std::to_string(MAX_EXPANDED_STEPS)
                + " path steps"
            );
        }
        spent += steps;
    }

private:
    uint64_t spent = 0;
};

} // namespace PathRepetitionLimits

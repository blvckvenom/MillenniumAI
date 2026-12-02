#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "graph_models/gql/conversions.h"
#include "query/executor/binding.h"
#include "query/executor/binding_iter/gql/call_procedure.h"
#include "query/executor/binding_iter/slice.h"
#include "query/procedure/procedure.h"
#include "query/procedure/procedure_context.h"
#include "query/var_id.h"

namespace {

// Yields the integers 1..total, either as a stream or all at once, and counts
// how many rows it was asked to produce.
class CountingProcedure : public GQL::Procedure {
public:
    CountingProcedure(int64_t total_, bool streams_, bool fail_on_open_ = false) :
        total { total_ },
        streams { streams_ },
        fail_on_open { fail_on_open_ }
    { }

    std::string name() const override { return "counting"; }
    std::vector<Parameter> parameters() const override { return {}; }
    std::vector<YieldField> yield_fields() const override
    {
        return { YieldField { "value", YieldType::INT } };
    }

    void execute(GQL::ProcedureContext& ctx) override
    {
        ++executions;
        for (int64_t i = 1; i <= total; ++i) {
            ++produced;
            ctx.yield("value", ctx.create_int(i));
            ctx.yield_row();
        }
    }

    std::unique_ptr<GQL::ProcedureRowStream> open_stream(GQL::ProcedureContext&) override
    {
        if (!streams) {
            return nullptr;
        }
        if (fail_on_open) {
            throw std::runtime_error("bad arguments");
        }
        ++opens;
        return std::make_unique<Stream>(*this);
    }

    int64_t total;
    bool streams;
    bool fail_on_open;
    int64_t produced = 0;
    int executions = 0;
    int opens = 0;

private:
    class Stream : public GQL::ProcedureRowStream {
    public:
        explicit Stream(CountingProcedure& owner_) : owner { owner_ } { }

        bool next(GQL::ProcedureContext& ctx) override
        {
            if (next_value > owner.total) {
                return false;
            }
            ++owner.produced;
            ctx.yield("value", ctx.create_int(next_value++));
            ctx.yield_row();
            return true;
        }

    private:
        CountingProcedure& owner;
        int64_t next_value = 1;
    };
};

std::unique_ptr<GQL::CallProcedure> make_call(CountingProcedure& procedure, VarId var, bool optional = false)
{
    std::vector<std::pair<std::string, VarId>> yield_items { { "value", var } };
    return std::make_unique<GQL::CallProcedure>(&procedure, std::vector<std::unique_ptr<BindingExpr>> {},
                                                std::move(yield_items), optional);
}

int64_t value_of(Binding& binding, VarId var)
{
    return GQL::Conversions::unpack_int(binding[var]);
}

} // namespace

TEST(CallProcedureStream, LimitStopsTheStream)
{
    CountingProcedure procedure(1000, true);
    const VarId var(0);
    Binding binding(1);

    Slice slice(make_call(procedure, var), 0, 3);
    slice.begin(binding);

    for (int64_t expected = 1; expected <= 3; ++expected) {
        ASSERT_TRUE(slice.next());
        EXPECT_EQ(value_of(binding, var), expected);
    }
    EXPECT_FALSE(slice.next());

    EXPECT_EQ(procedure.produced, 3);
    EXPECT_EQ(procedure.executions, 0);
}

TEST(CallProcedureStream, StreamRunsToItsEnd)
{
    CountingProcedure procedure(5, true);
    const VarId var(0);
    Binding binding(1);

    auto call = make_call(procedure, var);
    call->begin(binding);
    for (int64_t expected = 1; expected <= 5; ++expected) {
        ASSERT_TRUE(call->next());
        EXPECT_EQ(value_of(binding, var), expected);
    }
    EXPECT_FALSE(call->next());
    EXPECT_FALSE(call->next());
    EXPECT_EQ(procedure.produced, 5);
}

TEST(CallProcedureStream, ResetReopensTheStream)
{
    CountingProcedure procedure(4, true);
    const VarId var(0);
    Binding binding(1);

    auto call = make_call(procedure, var);
    call->begin(binding);
    ASSERT_TRUE(call->next());
    ASSERT_TRUE(call->next());

    call->reset();
    ASSERT_TRUE(call->next());
    EXPECT_EQ(value_of(binding, var), 1);
    EXPECT_EQ(procedure.opens, 2);
}

TEST(CallProcedureStream, ProcedureWithoutStreamStillMaterializes)
{
    CountingProcedure procedure(4, false);
    const VarId var(0);
    Binding binding(1);

    Slice slice(make_call(procedure, var), 0, 2);
    slice.begin(binding);
    ASSERT_TRUE(slice.next());
    EXPECT_EQ(value_of(binding, var), 1);
    ASSERT_TRUE(slice.next());
    EXPECT_EQ(value_of(binding, var), 2);
    EXPECT_FALSE(slice.next());

    EXPECT_EQ(procedure.executions, 1);
    EXPECT_EQ(procedure.produced, 4);
}

TEST(CallProcedureStream, OptionalCallTurnsAFailedOpenIntoOneNullRow)
{
    CountingProcedure procedure(4, true, true);
    const VarId var(0);
    Binding binding(1);

    auto call = make_call(procedure, var, true);
    call->begin(binding);
    ASSERT_TRUE(call->next());
    EXPECT_TRUE(binding[var].is_null());
    EXPECT_FALSE(call->next());
}

TEST(CallProcedureStream, FailedOpenPropagatesWithoutOptional)
{
    CountingProcedure procedure(4, true, true);
    const VarId var(0);
    Binding binding(1);

    auto call = make_call(procedure, var);
    call->begin(binding);
    EXPECT_THROW(call->next(), std::runtime_error);
}

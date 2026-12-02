#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "query/exceptions.h"
#include "query/parser/op/sparql/op_visitor.h"
#include "query/parser/op/sparql/ops.h"
#include "query/parser/paths/path_repetition_limits.h"
#include "query/query_context.h"
#include "query/rewriter/sparql/op/default_expr_visitor.h"

namespace SPARQL {

// Counts the path steps an operation holds: the nodes of each path left as a
// path, and each triple that a path sequence became. Translating a sequence
// links its steps through fresh internal variables, and nothing else puts
// an internal variable in a triple, so those triples are told apart by them.
// Paths inside EXISTS and NOT EXISTS count too.
class PathStepCounter : public OpVisitor {
public:
    uint64_t steps = 0;

    void visit(OpBasicGraphPattern& op) override
    {
        for (auto& triple : op.triples) {
            count(triple);
        }
        for (auto& path : op.paths) {
            steps += PathRepetitionLimits::size(*path.path);
        }
    }

    void visit(OpTriple& op) override
    {
        count(op);
    }

    void visit(OpPath& op) override
    {
        steps += PathRepetitionLimits::size(*op.path);
    }

    void visit(OpAsk& op) override
    {
        op.op->accept_visitor(*this);
    }

    void visit(OpBind& op) override
    {
        op.op->accept_visitor(*this);
        count(*op.expr);
    }

    void visit(OpConstruct& op) override
    {
        op.op->accept_visitor(*this);
    }

    void visit(OpDescribe& op) override
    {
        if (op.op != nullptr) {
            op.op->accept_visitor(*this);
        }
    }

    void visit(OpEmpty& op) override
    {
        if (op.deleted_op.has_value()) {
            op.deleted_op.value()->accept_visitor(*this);
        }
    }

    void visit(OpFilter& op) override
    {
        op.op->accept_visitor(*this);
        for (auto& filter : op.filters) {
            count(*filter);
        }
    }

    void visit(OpFrom& op) override
    {
        op.op->accept_visitor(*this);
    }

    void visit(OpGraph& op) override
    {
        op.op->accept_visitor(*this);
    }

    void visit(OpGroupBy& op) override
    {
        op.op->accept_visitor(*this);
        for (auto& item : op.items) {
            count(*item.first);
        }
    }

    void visit(OpHaving& op) override
    {
        op.op->accept_visitor(*this);
        for (auto& expr : op.exprs) {
            count(*expr);
        }
    }

    void visit(OpJoin& op) override
    {
        op.lhs->accept_visitor(*this);
        op.rhs->accept_visitor(*this);
    }

    void visit(OpMinus& op) override
    {
        op.lhs->accept_visitor(*this);
        op.rhs->accept_visitor(*this);
    }

    void visit(OpNotExists& op) override
    {
        op.lhs->accept_visitor(*this);
        op.rhs->accept_visitor(*this);
    }

    void visit(OpOptional& op) override
    {
        op.lhs->accept_visitor(*this);
        op.rhs->accept_visitor(*this);
    }

    void visit(OpOrderBy& op) override
    {
        op.op->accept_visitor(*this);
        for (auto& item : op.items) {
            if (std::holds_alternative<std::unique_ptr<Expr>>(item)) {
                count(*std::get<std::unique_ptr<Expr>>(item));
            }
        }
    }

    void visit(OpProcedure& op) override
    {
        for (auto& expr : op.argument_exprs) {
            count(*expr);
        }
    }

    void visit(OpSelect& op) override
    {
        op.op->accept_visitor(*this);
        for (auto& expr : op.vars_exprs) {
            if (expr != nullptr) {
                count(*expr);
            }
        }
    }

    void visit(OpSemiJoin& op) override
    {
        op.lhs->accept_visitor(*this);
        op.rhs->accept_visitor(*this);
    }

    void visit(OpSequence& op) override
    {
        for (auto& child : op.ops) {
            child->accept_visitor(*this);
        }
    }

    void visit(OpService& op) override
    {
        op.op->accept_visitor(*this);
    }

    void visit(OpUnion& op) override
    {
        for (auto& child : op.unions) {
            child->accept_visitor(*this);
        }
    }

    void visit(OpShow&) override { }
    void visit(OpUnitTable&) override { }
    void visit(OpValues&) override { }

    void visit(OpCreateHNSWIndex&) override { }
    void visit(OpCreateTextIndex&) override { }
    void visit(OpDeleteData&) override { }
    void visit(OpInsertData&) override { }
    void visit(OpUpdate&) override { }

    // Counts the path steps of the EXISTS and NOT EXISTS in `expr`.
    void count(Expr& expr)
    {
        InExpr visitor(*this);
        expr.accept_visitor(visitor);
    }

private:
    class InExpr : public DefaultExprVisitor {
    public:
        PathStepCounter& counter;

        InExpr(PathStepCounter& counter) :
            counter(counter)
        { }

        void visit(ExprExists& e) override
        {
            e.op->accept_visitor(counter);
        }

        void visit(ExprNotExists& e) override
        {
            e.op->accept_visitor(counter);
        }
    };

    void count(const OpTriple& triple)
    {
        auto& ctx = get_query_ctx();
        if ((triple.subject.is_var() && ctx.is_internal(triple.subject.get_var()))
            || (triple.object.is_var() && ctx.is_internal(triple.object.get_var())))
        {
            steps++;
        }
    }
};

// Distributing a join, an OPTIONAL or a MINUS over a UNION gives every branch
// of the UNION its own copy of the other operand, and the branches multiply:
// a join of k UNIONs of two branches each ends as a UNION of 2^k branches,
// each with a copy of all that is joined with them. Sixteen such UNIONs held
// a Debug worker 159 s and took 3.7 GB while the plan was built, and a path
// at the edge of the budget of path repetitions was copied into every
// branch, outside that budget. Distributing a FILTER over a UNION copies the
// filter into every branch in the same way: a filter with a path in an
// EXISTS, over 40,000 branches, took more than 4 GB in 12 s. The rules charge
// each distribution here before they copy anything, and so does the rewriting
// of a filter into conjunctive form for the copies it makes.
class UnionDistributionBudget {
public:
    // How many branches the distributions of one query may make in all. A
    // branch made inside another counts again, and the rounds of rewriting
    // distribute some branches more than once, so the count grows faster
    // than the product of the sizes of the UNIONs: eight joined UNIONs of two
    // branches make 3586, nine pass the limit. The SPARQL test suites make 8
    // at most.
    static constexpr uint64_t MAX_BRANCHES = 4096;

    explicit UnionDistributionBudget(PathRepetitionLimits::Budget& path_budget) :
        path_budget(path_budget)
    { }

    // Charges giving each of the `branches` branches of a UNION its own copy
    // of `copied`, or refuses the query with a QueryException that names the
    // limit it would pass. Every copy after the first, which stands in for
    // `copied` itself, is charged to the budget of path repetitions for the
    // path steps it holds.
    void charge(uint64_t branches, Op& copied)
    {
        charge_branches(branches);
        PathStepCounter counter;
        copied.accept_visitor(counter);
        charge_branch_copies(branches, counter.steps);
    }

    // Charges giving each of the `branches` branches of a UNION its own copy
    // of the expressions of a FILTER, `copied`, as charge() does for an
    // operation.
    void charge(uint64_t branches, const std::vector<std::unique_ptr<Expr>>& copied)
    {
        charge_branches(branches);
        PathStepCounter counter;
        for (auto& expr : copied) {
            counter.count(*expr);
        }
        charge_branch_copies(branches, counter.steps);
    }

    // Charges one more copy of `copied`, which rewriting a filter into
    // conjunctive form puts into a second clause, to the budget of path
    // repetitions for the path steps it holds. Without a path the copy is
    // charged nothing: the rewriting checks the query's timeout instead.
    void charge_clause_copy(Expr& copied)
    {
        PathStepCounter counter;
        counter.count(copied);
        path_budget.charge_copies(counter.steps, "paths into the clauses of a filter in conjunctive form");
    }

private:
    PathRepetitionLimits::Budget& path_budget;

    uint64_t made = 0;

    void charge_branches(uint64_t branches)
    {
        if (branches > MAX_BRANCHES - made) {
            throw QueryException(
                "distributing the UNIONs of this query would make more than " + std::to_string(MAX_BRANCHES)
                + " branches"
            );
        }
        made += branches;
    }

    void charge_branch_copies(uint64_t branches, uint64_t steps)
    {
        if (branches > 1) {
            // No overflow: branches is at most MAX_BRANCHES, and an operation
            // holds no more steps than fit in memory.
            path_budget.charge_copies(steps * (branches - 1), "paths into the branches of UNIONs");
        }
    }
};

} // namespace SPARQL

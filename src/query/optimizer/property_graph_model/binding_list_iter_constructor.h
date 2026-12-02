#pragma once

#include <memory>

#include "query/executor/binding_iter.h"
#include "query/executor/binding_iter/aggregation/agg.h"
#include "query/executor/binding_iter/gql/path_binding_iter.h"
#include "query/optimizer/plan/plan.h"
#include "query/parser/expr/gql/expr.h"
#include "query/parser/expr/gql/expr_property.h"
#include "query/parser/op/gql/op_visitor.h"

namespace GQL {

class PathBindingIterConstructor : public OpVisitor {
public:
    // Bound on the base plans the join optimizer receives over one query: the
    // steps of the joins that find its linear patterns, that is their edges,
    // the nodes no edge reaches, and their properties and labels, counted
    // after the rewriting has pushed the properties and labels of every WHERE
    // into each pattern that holds their variable. The greedy optimizer
    // clones the plan built so far for every candidate at every step and
    // nothing interrupts it, so one call takes time that grows with the cube
    // of its base plans, and a sum of cubes is at most the cube of the sum:
    // bounding the sum over the query bounds every way of splitting it,
    // whichever rewriting produced the base plans. 300 is 50 times the
    // largest count in the GQL test suites (6) and 75 times the largest in
    // 78000 generated queries (4), and the slowest measured shape,
    // `MATCH (s)-[]->()` repeated 300 times (unlabeled edges in a row), keeps
    // the optimizer of a Release build about 1.03 s; 500 kept it 4.5 s.
    static constexpr size_t MAX_JOIN_STEPS = 300;

    PathBindingIterConstructor() = default;

    void handle_order_by(
        std::vector<std::unique_ptr<Expr>>& items,
        std::vector<bool>& ascending_order,
        std::vector<bool>& null_order
    );

    void visit(OpQueryStatements& op) override;
    void visit(OpFilter& op) override;
    void visit(OpLet& op) override;
    void visit(OpOrderBy&) override;
    void visit(OpGroupBy&) override;

    void visit(OpReturn&) override;
    void visit(OpGraphPattern&) override;
    void visit(OpBasicGraphPattern&) override;
    void visit(OpGraphPatternList&) override;
    void visit(OpWhere&) override;
    void visit(OpPathUnion&) override;
    void visit(OpRepetition&) override;
    void visit(OpLinearPattern& op) override;

    void visit(OpNode&) override;
    void visit(OpEdge&) override;
    void visit(OpUnitTable& op) override;
    void visit(OpEmpty&) override;
    void visit(OpCallProcedure& op) override;

    std::unique_ptr<BindingIter> tmp_iter;

    bool grouping = false;
    std::set<VarId> group_saved_vars;
    std::map<VarId, std::unique_ptr<Agg>> aggregations;

    std::map<ExprProperty, bool> used_properties;

private:
    std::unique_ptr<BindingIter> get_pending_properties(std::unique_ptr<BindingIter> binding_iter);

    bool is_first_iter = true;
    bool is_first_gp = true;

    std::vector<VarId> return_op_vars;

    std::set<VarId> group_vars;
    bool has_group_by = false;

    std::set<VarId> seen_nodes;
    std::set<VarId> possible_disjoint_nodes;
    std::set<VarId> assigned_vars;
    std::set<VarId> graph_pattern_vars;
    std::vector<VarId> linear_pattern_vars;
    std::set<std::pair<VarId, ObjectId>> setted_vars;
    std::vector<std::unique_ptr<Plan>> base_plans;

    // Base plans given to the optimizer so far while building this query.
    size_t join_steps = 0;

    std::unique_ptr<PathBindingIter> tmp_path;
};

} // namespace GQL

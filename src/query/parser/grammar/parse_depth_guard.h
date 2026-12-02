#pragma once

#include <string>
#include <utility>
#include <vector>

#include "antlr4-runtime.h"
#include "query/exceptions.h"

// Rejects a query whose parser recursion grows deeper than a limit, counted
// while the parser runs. The parser reports every rule it enters and leaves,
// so nested parentheses, NOT, CASE and every other rule invoked inside another
// one add levels. An operator of a left recursive chain such as a + b + c does
// not: the parser handles the chain in a loop that reports leaving one level
// and entering another for each operator, so the count stays the same while
// the tree it builds grows one level deeper. check_parse_tree_depth bounds
// that tree once the parser is done.
class ParseDepthGuard : public antlr4::tree::ParseTreeListener {
public:
    explicit ParseDepthGuard(size_t max_depth) :
        max_depth(max_depth)
    { }

    void enterEveryRule(antlr4::ParserRuleContext* ctx) override
    {
        if (++depth > max_depth) {
            antlr4::Token* start = ctx->getStart();
            throw QueryParsingException(
                "query nested too deeply: more than " + std::to_string(max_depth)
                    + " grammar rules open inside one another",
                start != nullptr ? start->getLine() : 0,
                start != nullptr ? start->getCharPositionInLine() : 0
            );
        }
    }

    void exitEveryRule(antlr4::ParserRuleContext*) override
    {
        if (depth > 0) {
            depth--;
        }
    }

    void visitTerminal(antlr4::tree::TerminalNode*) override { }

    void visitErrorNode(antlr4::tree::ErrorNode*) override { }

private:
    size_t max_depth;
    size_t depth = 0;
};

// Rejects a parse tree with more than max_depth rule levels on some path from
// the root, the root counting as level one. The query builder and the
// expression visitors recurse once per level, and each operator of a left
// recursive chain adds a level that ParseDepthGuard does not see. The walk
// keeps its own stack, so measuring a tree of any depth cannot exhaust the
// thread's stack.
inline void check_parse_tree_depth(antlr4::ParserRuleContext* root, size_t max_depth)
{
    std::vector<std::pair<antlr4::tree::ParseTree*, size_t>> pending;
    pending.emplace_back(root, 1);
    while (!pending.empty()) {
        auto [node, depth] = pending.back();
        pending.pop_back();
        if (depth > max_depth) {
            antlr4::Token* start = static_cast<antlr4::ParserRuleContext*>(node)->getStart();
            throw QueryParsingException(
                "query nested too deeply: its parse tree has more than " + std::to_string(max_depth)
                    + " levels; each operator of a chain such as a OR b OR c adds a level,"
                    + " and IN [...] avoids them for lists of values",
                start != nullptr ? start->getLine() : 0,
                start != nullptr ? start->getCharPositionInLine() : 0
            );
        }
        for (antlr4::tree::ParseTree* child : node->children) {
            if (child->getTreeType() == antlr4::tree::ParseTreeType::RULE) {
                pending.emplace_back(child, depth + 1);
            }
        }
    }
}

#pragma once

// directional_release_steps.h
//
// What the symmetric GPU pin does with the directional topology tiers (the
// fwd and rev L1/L2 tiers and their L3 sidecars) once the merged undirected
// slice serves every lookup. The engine has two places where it can release
// them, and MDB_GNN_RELEASE_DIRECTIONAL_TIERS picks which of them act. The
// table lives here, apart from the engine, so a unit test can pin it down
// without a GPU or a projection.

#include <string>

namespace mdb::gnn {

// The two sites, in run order:
//  - before the pin, taken only when the baked topology_sym.csr is present:
//    the pin then copies the slice from that file and never reads the tiers;
//  - after the pin, taken when the site before it was not: the in-RAM merge
//    fallback reads the tiers to build the slice, so it can free them only
//    once the slice is pinned.
// Each site captures the RSS high-water mark and resets it whether or not it
// releases anything, so the peak telemetry covers the same windows in every
// mode.
struct DirectionalReleaseSteps {
    bool pre_pin_site       = false;  // the site before the pin runs
    bool release_before_pin = false;  // and releases the tiers there
    bool release_after_pin  = false;  // the site after the pin releases them
};

// "before" is the default rule: release before the pin when the baked slice
// is present, otherwise after it. "after" skips the site before the pin, so
// the tiers are released after the pin even when the slice was baked, which
// is the order the code had before the release moved ahead of the pin.
// "never" keeps both sites for their telemetry and releases nothing. Any
// other string reads as "before"; the engine passes only the values the
// registry accepts.
inline DirectionalReleaseSteps directional_release_steps(const std::string& mode,
                                                         bool               sym_present) {
    DirectionalReleaseSteps s;
    s.pre_pin_site       = sym_present && mode != "after";
    s.release_before_pin = s.pre_pin_site && mode != "never";
    s.release_after_pin  = !s.pre_pin_site && mode != "never";
    return s;
}

} // namespace mdb::gnn

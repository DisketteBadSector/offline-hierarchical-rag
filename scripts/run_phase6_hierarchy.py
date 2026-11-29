"""Phase 6 pipeline runner: Organizational Hierarchy, Layer Registry, NodePath, Leaf Boundaries & R-01..R-08 Evidence.

Usage:
    python scripts/run_phase6_hierarchy.py
    python scripts/run_phase6_hierarchy.py --fixtures data/fixtures --out temp/phase6-report
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from offline_rag.application import HierarchyApplicationService
from offline_rag.domain.organization import (
    BoundaryType,
    Layer,
    Node,
    NodeTransferConfig,
    OrganizationHierarchyValidator,
)
from offline_rag.domain.shared import (
    HierarchyRuleViolationError,
    LayerIndex,
    NodeIdentifier,
)
from offline_rag.infrastructure import FixtureConfigLoader

DEFAULT_FIXTURES = REPO_ROOT / "data" / "fixtures"
DEFAULT_OUT = REPO_ROOT / "temp" / "phase6-report"


def _print_header(title: str) -> None:
    print("=" * 78)
    print(title)
    print("=" * 78)


def inspect_layers_and_nodes(
    svc: HierarchyApplicationService,
    layers: tuple[Layer, ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect layer registry membership and per-node ancestry/transfer details."""
    layer_rows: list[dict[str, Any]] = []
    node_rows: list[dict[str, Any]] = []

    for lyr in layers:
        layer_entity, members = svc.get_layer_membership(lyr.layer_index)
        rule = layer_entity.transfer_rule
        layer_rows.append(
            {
                "layer_index": layer_entity.layer_index.value,
                "name": layer_entity.name,
                "required": layer_entity.required,
                "member_count": len(members),
                "member_ids": [str(m.node_id) for m in members],
                "transfer_rule": (
                    {
                        "target_layer_index": rule.target_layer_index.value,
                        "detail_level": str(rule.detail_level),
                        "usage_scope": rule.usage_scope,
                        "max_length": rule.max_length,
                        "min_judge_score": rule.min_judge_score.min_acceptable_score,
                        "required_fields": list(rule.required_fields),
                    }
                    if rule is not None
                    else None
                ),
            }
        )

        for node in members:
            path = svc.get_node_ancestry_path(node.node_id)
            subtree = svc.list_subtree_nodes(node.node_id)
            eff_rule = (
                svc.get_effective_transfer_rule(node.node_id)
                if node.can_transfer_upward
                else None
            )
            node_rows.append(
                {
                    "node_id": str(node.node_id),
                    "name": node.name,
                    "layer_index": node.layer_index.value,
                    "parent_node_id": str(node.parent_node_id) if node.parent_node_id else "",
                    "ancestry_path": str(path),
                    "depth": path.depth,
                    "activity_domain": node.activity_domain,
                    "boundary_type": node.boundary_type.value,
                    "confidentiality": node.confidentiality,
                    "tracks_internal_substructure": node.tracks_internal_substructure,
                    "can_have_children": node.can_have_children,
                    "can_transfer_upward": node.can_transfer_upward,
                    "descendant_ids": [str(d.node_id) for d in subtree],
                    "target_rule_layer": (
                        eff_rule.target_layer_index.value if eff_rule is not None else ""
                    ),
                    "effective_detail_level": (
                        str(eff_rule.detail_level) if eff_rule is not None else ""
                    ),
                    "effective_required_fields": (
                        list(eff_rule.required_fields) if eff_rule is not None else []
                    ),
                }
            )

    return layer_rows, node_rows


def run_workflow_simulations(svc: HierarchyApplicationService) -> list[dict[str, Any]]:
    """Simulate Phase 6 node registration, profile update, and LEAF boundary transition."""
    simulations: list[dict[str, Any]] = []

    # 1. Transition N-300 (childless INTERMEDIATE node) to terminal LEAF boundary
    updated_n300 = svc.update_node(
        NodeIdentifier("N-300"),
        name="تیم پروژه پ (نهایی‌شده)",
        boundary_type=BoundaryType.LEAF,
        attributes={"team_size": "6", "phase": "6"},
    )
    simulations.append(
        {
            "action": "mark_node_as_leaf_and_update_attributes",
            "node_id": str(updated_n300.node_id),
            "new_boundary_type": updated_n300.boundary_type.value,
            "tracks_internal_substructure": updated_n300.tracks_internal_substructure,
            "attributes": dict(updated_n300.attributes),
            "passed": (
                updated_n300.is_leaf
                and not updated_n300.tracks_internal_substructure
                and updated_n300.attributes.get("team_size") == "6"
            ),
        }
    )

    # 2. Register a new specialized unit N-205 under N-100 at Layer 2
    new_node = svc.register_node(
        Node(
            node_id=NodeIdentifier("N-205"),
            name="واحد مهندسی دانش ج",
            layer_index=LayerIndex(2),
            parent_node_id=NodeIdentifier("N-100"),
            activity_domain="مهندسی دانش و هسته RAG",
            boundary_type=BoundaryType.LEAF,
            confidentiality="internal",
            transfer=NodeTransferConfig(
                rule_layer_index=LayerIndex(1),
                extra_required_fields=("architecture_notes",),
                excluded_topics=("raw_debug_logs",),
            ),
        )
    )
    eff_n205 = svc.get_effective_transfer_rule(new_node.node_id)
    path_n205 = svc.get_node_ancestry_path(new_node.node_id)
    simulations.append(
        {
            "action": "register_new_node_with_custom_transfer_overrides",
            "node_id": str(new_node.node_id),
            "ancestry_path": str(path_n205),
            "effective_required_fields": list(eff_n205.required_fields),
            "excluded_topics": list(eff_n205.excluded_topics),
            "passed": (
                str(path_n205) == "N-000/N-100/N-205"
                and "architecture_notes" in eff_n205.required_fields
            ),
        }
    )

    return simulations


def prove_r01_to_r08_enforcement(
    svc: HierarchyApplicationService,
    layers: tuple[Layer, ...],
    nodes: tuple[Node, ...],
) -> list[dict[str, Any]]:
    """Execute negative checks for each rule R-01..R-08 and capture violation evidence."""
    checks: list[tuple[str, str, Callable[[], Any]]] = [
        (
            "R-01",
            "هر گره دقیقاً یک لایه اصلی معتبر و ثبت‌شده دارد",
            lambda: OrganizationHierarchyValidator.validate_hierarchy(
                [lyr for lyr in layers if lyr.layer_index.value != 3], nodes
            ),
        ),
        (
            "R-02",
            "هر گره غیرریشه دقیقاً یک گره والد معتبر دارد",
            lambda: Node(
                node_id=NodeIdentifier("N-190"),
                name="گره بدون والد",
                layer_index=LayerIndex(1),
                parent_node_id=None,
                activity_domain="فناوری",
                boundary_type=BoundaryType.INTERMEDIATE,
                transfer=NodeTransferConfig(rule_layer_index=LayerIndex(0)),
            ),
        ),
        (
            "R-03",
            "LayerIndex گره والد باید کوچک‌تر از LayerIndex فرزند باشد",
            lambda: svc.register_node(
                Node(
                    node_id=NodeIdentifier("N-191"),
                    name="فرزند در لایه بالاتر از والد",
                    layer_index=LayerIndex(1),
                    parent_node_id=NodeIdentifier("N-200"),
                    activity_domain="فناوری",
                    boundary_type=BoundaryType.INTERMEDIATE,
                    transfer=NodeTransferConfig(rule_layer_index=LayerIndex(0)),
                )
            ),
        ),
        (
            "R-04",
            "گره برگ (LEAF) نمی‌تواند فرزند داشته باشد یا گره دارای فرزند برگ شود",
            lambda: svc.mark_node_as_leaf(NodeIdentifier("N-200")),
        ),
        (
            "R-05",
            "حوزه فعالیت گره الزامی و غیرخالی است",
            lambda: Node(
                node_id=NodeIdentifier("N-192"),
                name="گره فاقد حوزه فعالیت",
                layer_index=LayerIndex(1),
                parent_node_id=NodeIdentifier("N-000"),
                activity_domain="   ",
                boundary_type=BoundaryType.INTERMEDIATE,
                transfer=NodeTransferConfig(rule_layer_index=LayerIndex(0)),
            ),
        ),
        (
            "R-06",
            "هر لایه اجباری (۰ تا ۳) حداقل یک گره عضو دارد",
            lambda: OrganizationHierarchyValidator.validate_hierarchy(
                layers, [n for n in nodes if n.layer_index.value != 3]
            ),
        ),
        (
            "R-07",
            "ruleLayerIndex در تنظیمات انتقال باید برابر LayerIndex گره منهای ۱ باشد",
            lambda: Node(
                node_id=NodeIdentifier("N-390"),
                name="گره با قاعده انتقال ناهمسو",
                layer_index=LayerIndex(3),
                parent_node_id=NodeIdentifier("N-200"),
                activity_domain="پژوهش",
                boundary_type=BoundaryType.LEAF,
                transfer=NodeTransferConfig(rule_layer_index=LayerIndex(0)),
            ),
        ),
        (
            "R-08",
            "گره‌های ROOT و KNOWLEDGE_SOURCE فاقد انتقال به بالا و سایر گره‌ها ملزم به آن هستند",
            lambda: Node(
                node_id=NodeIdentifier("N-290"),
                name="گره میانی فاقد تنظیمات انتقال",
                layer_index=LayerIndex(2),
                parent_node_id=NodeIdentifier("N-100"),
                activity_domain="پژوهش",
                boundary_type=BoundaryType.INTERMEDIATE,
                transfer=None,
            ),
        ),
    ]

    evidence: list[dict[str, Any]] = []
    for expected_rule, description, fn in checks:
        try:
            fn()
            evidence.append(
                {
                    "rule_id": expected_rule,
                    "description": description,
                    "passed": False,
                    "actual": "no error raised",
                }
            )
        except HierarchyRuleViolationError as exc:
            evidence.append(
                {
                    "rule_id": expected_rule,
                    "description": description,
                    "passed": exc.rule_id == expected_rule,
                    "actual": str(exc),
                }
            )
    return evidence


def write_nodes_csv(path: Path, node_rows: list[dict[str, Any]]) -> None:
    columns = (
        "node_id",
        "name",
        "layer_index",
        "parent_node_id",
        "ancestry_path",
        "depth",
        "boundary_type",
        "tracks_internal_substructure",
        "can_transfer_upward",
        "target_rule_layer",
        "effective_detail_level",
        "effective_required_fields",
    )
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(columns)
        for row in node_rows:
            writer.writerow(
                [
                    row["node_id"],
                    row["name"],
                    row["layer_index"],
                    row["parent_node_id"],
                    row["ancestry_path"],
                    row["depth"],
                    row["boundary_type"],
                    row["tracks_internal_substructure"],
                    row["can_transfer_upward"],
                    row["target_rule_layer"],
                    row["effective_detail_level"],
                    ";".join(row["effective_required_fields"]),
                ]
            )


def write_rules_csv(path: Path, evidence: list[dict[str, Any]]) -> None:
    columns = ("rule_id", "passed", "description", "actual")
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(columns)
        for row in evidence:
            writer.writerow(
                [row["rule_id"], row["passed"], row["description"], row["actual"]]
            )


def _unlink_sqlite_files(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.exists():
            candidate.unlink()


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

    parser = argparse.ArgumentParser(description="Phase 6 organizational hierarchy runner.")
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--db", type=Path, default=None, help="SQLite database path (default: <out>/offline_rag.db).")
    parser.add_argument("--in-memory", action="store_true", help="Use in-memory persistence instead of SQLite.")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")

    db_path = args.db or (args.out / "offline_rag.db")
    if args.in_memory:
        uow: Any = FixtureConfigLoader.bootstrap_in_memory_uow(args.fixtures)
    else:
        _unlink_sqlite_files(db_path)
        uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, args.fixtures)
    try:
        svc = HierarchyApplicationService(uow)
        layers = tuple(uow.layers.list_layers())
        initial_nodes = tuple(uow.nodes.list_all())

        layer_rows, node_rows = inspect_layers_and_nodes(svc, layers)
        _print_header(
            f"[1] LAYER REGISTRY — {len(layer_rows)} layers / {len(node_rows)} initial nodes"
        )
        for lrow in layer_rows:
            print(
                f"  ✓ Layer {lrow['layer_index']} ({lrow['name']}) | "
                f"required={lrow['required']} | members={lrow['member_ids']}"
            )

        _print_header("[2] NODE PATHS & EFFECTIVE TRANSFER RULES")
        for nrow in node_rows:
            print(
                f"  ✓ {nrow['node_id']:<6} path={nrow['ancestry_path']:<23} "
                f"boundary={nrow['boundary_type']:<16} "
                f"substructure={str(nrow['tracks_internal_substructure']):<5} "
                f"detail={nrow['effective_detail_level'] or 'N/A'}"
            )

        simulations = run_workflow_simulations(svc)
        _print_header("[3] PHASE 6 WORKFLOW SIMULATIONS")
        for sim in simulations:
            mark = "✓" if sim["passed"] else "✗"
            print(f"  {mark} {sim['action']:<48} node={sim['node_id']}")

        evidence = prove_r01_to_r08_enforcement(svc, layers, initial_nodes)
        _print_header("[4] HIERARCHY INVARIANT EVIDENCE (R-01 .. R-08)")
        for row in evidence:
            mark = "✓" if row["passed"] else "✗"
            print(f"  {mark} {row['rule_id']} — {row['actual'][:68]}")

        json_path = args.out / "phase6-report.json"
        nodes_csv = args.out / "phase6-nodes-ledger.csv"
        rules_csv = args.out / "phase6-rules-evidence.csv"

        summary = {
            "started_at": started_at,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "fixtures_dir": str(args.fixtures),
            "layers": layer_rows,
            "nodes": node_rows,
            "workflow_simulations": simulations,
            "invariant_evidence": evidence,
            "all_passed": all(s["passed"] for s in simulations)
            and all(e["passed"] for e in evidence),
        }
        json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        write_nodes_csv(nodes_csv, node_rows)
        write_rules_csv(rules_csv, evidence)

        _print_header("[5] ARTIFACTS")
        print(f"  JSON summary   : {json_path}")
        print(f"  Nodes ledger   : {nodes_csv}")
        print(f"  Rules evidence : {rules_csv}")
        if not args.in_memory:
            print(f"  SQLite DB      : {db_path}")
        print("=" * 78)

        assert summary["all_passed"], "One or more Phase 6 checks failed!"
        return 0
    finally:
        if hasattr(uow, "close"):
            uow.close()


if __name__ == "__main__":
    sys.exit(main())

"""Unit tests for Organizational Hierarchy (R-01 to R-08) and YAML Fixture loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from offline_rag.domain.organization import (
    BoundaryType,
    Layer,
    LayerTransferRule,
    Node,
    NodeTransferConfig,
    OrganizationHierarchyValidator,
)
from offline_rag.domain.shared import (
    HierarchyRuleViolationError,
    LayerIndex,
    NodeIdentifier,
    TransferDetailLevel,
)
from offline_rag.infrastructure.config import FixtureConfigLoader

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES_DIR = REPO_ROOT / "data" / "fixtures"


def test_load_real_nodes_and_layers_fixtures_passes_r01_to_r08() -> None:
    """Directly load data/fixtures/nodes.yaml and layers.yaml and validate R-01..R-08."""
    layers, nodes, rules = FixtureConfigLoader.load_hierarchy(
        nodes_yaml_path=FIXTURES_DIR / "nodes.yaml",
        layers_yaml_path=FIXTURES_DIR / "layers.yaml",
    )
    assert len(layers) == 5
    assert len(nodes) == 6
    assert len(rules) == 4

    rule_by_idx = {r.target_layer_index.value: r for r in rules}
    assert rule_by_idx[3].usage_scope == "intra_layer_or_audit"
    assert rule_by_idx[0].usage_scope == "upward_transfer"

    node_by_id = {str(n.node_id): n for n in nodes}
    n300 = node_by_id["N-300"]
    eff_fields = n300.effective_required_fields(rule_by_idx[2])
    assert "test_notes" in eff_fields
    assert "methods" in eff_fields


def test_rule_r01_node_must_have_valid_registered_layer() -> None:
    layers, nodes, rules = FixtureConfigLoader.load_hierarchy(
        FIXTURES_DIR / "nodes.yaml", FIXTURES_DIR / "layers.yaml"
    )
    # Remove layer 3 from registered layers -> violates R-01 for N-300 and N-301
    incomplete_layers = [lyr for lyr in layers if lyr.layer_index.value != 3]
    with pytest.raises(HierarchyRuleViolationError) as exc_info:
        OrganizationHierarchyValidator.validate_hierarchy(incomplete_layers, nodes, rules)
    assert exc_info.value.rule_id == "R-01"


def test_rule_r02_every_non_root_node_must_have_valid_parent() -> None:
    with pytest.raises(HierarchyRuleViolationError) as exc_info:
        Node(
            node_id=NodeIdentifier("N-100"),
            name="سازمان بدون والد",
            layer_index=LayerIndex(1),
            parent_node_id=None,
            activity_domain="فناوری",
            boundary_type=BoundaryType.INTERMEDIATE,
            transfer=NodeTransferConfig(rule_layer_index=LayerIndex(0)),
        )
    assert exc_info.value.rule_id == "R-02"


def test_rule_r03_parent_layer_index_must_be_smaller_than_child() -> None:
    layers, nodes, rules = FixtureConfigLoader.load_hierarchy(
        FIXTURES_DIR / "nodes.yaml", FIXTURES_DIR / "layers.yaml"
    )
    # Child at layer 1 pointing to parent N-200 at layer 2 -> violates R-03
    bad_child = Node(
        node_id=NodeIdentifier("N-199"),
        name="گره نامعتبر",
        layer_index=LayerIndex(1),
        parent_node_id=NodeIdentifier("N-200"),
        activity_domain="فناوری",
        boundary_type=BoundaryType.INTERMEDIATE,
        transfer=NodeTransferConfig(rule_layer_index=LayerIndex(0)),
    )
    with pytest.raises(HierarchyRuleViolationError) as exc_info:
        OrganizationHierarchyValidator.validate_hierarchy(layers, [*nodes, bad_child], rules)
    assert exc_info.value.rule_id == "R-03"


def test_rule_r04_leaf_node_cannot_have_children() -> None:
    layers, nodes, rules = FixtureConfigLoader.load_hierarchy(
        FIXTURES_DIR / "nodes.yaml", FIXTURES_DIR / "layers.yaml"
    )
    # N-301 is a LEAF node at layer 3; adding a child at layer 4 pointing to N-301 violates R-04
    child_of_leaf = Node(
        node_id=NodeIdentifier("N-401"),
        name="زیرمجموعه گره برگ",
        layer_index=LayerIndex(4),
        parent_node_id=NodeIdentifier("N-301"),
        activity_domain="آرشیو",
        boundary_type=BoundaryType.KNOWLEDGE_SOURCE,
        transfer=None,
    )
    with pytest.raises(HierarchyRuleViolationError) as exc_info:
        OrganizationHierarchyValidator.validate_hierarchy(layers, [*nodes, child_of_leaf], rules)
    assert exc_info.value.rule_id == "R-04"


def test_rule_r05_activity_domain_is_mandatory_and_non_empty() -> None:
    with pytest.raises(HierarchyRuleViolationError) as exc_info:
        Node(
            node_id=NodeIdentifier("N-000"),
            name="ریشه",
            layer_index=LayerIndex(0),
            parent_node_id=None,
            activity_domain="   ",
            boundary_type=BoundaryType.ROOT,
            transfer=None,
        )
    assert exc_info.value.rule_id == "R-05"


def test_rule_r06_every_required_layer_0_to_3_must_have_at_least_one_node() -> None:
    layers, nodes, rules = FixtureConfigLoader.load_hierarchy(
        FIXTURES_DIR / "nodes.yaml", FIXTURES_DIR / "layers.yaml"
    )
    # Remove all layer 3 nodes (so layer 2 has no children and layer 3 is empty) -> violates R-06
    nodes_without_layer3 = [n for n in nodes if n.layer_index.value != 3]
    with pytest.raises(HierarchyRuleViolationError) as exc_info:
        OrganizationHierarchyValidator.validate_hierarchy(layers, nodes_without_layer3, rules)
    assert exc_info.value.rule_id == "R-06"


def test_rule_r07_transfer_rule_layer_index_must_equal_layer_minus_one() -> None:
    with pytest.raises(HierarchyRuleViolationError) as exc_info:
        Node(
            node_id=NodeIdentifier("N-300"),
            name="تیم پروژه",
            layer_index=LayerIndex(3),
            parent_node_id=NodeIdentifier("N-200"),
            activity_domain="RAG",
            boundary_type=BoundaryType.INTERMEDIATE,
            transfer=NodeTransferConfig(rule_layer_index=LayerIndex(1)),  # Should be 2
        )
    assert exc_info.value.rule_id == "R-07"


def test_rule_r08_root_and_knowledge_source_transfer_null_others_mandatory() -> None:
    # ROOT with non-null transfer violates R-08
    with pytest.raises(HierarchyRuleViolationError) as exc_info:
        Node(
            node_id=NodeIdentifier("N-000"),
            name="ریشه",
            layer_index=LayerIndex(0),
            parent_node_id=None,
            activity_domain="راهبری",
            boundary_type=BoundaryType.ROOT,
            transfer=NodeTransferConfig(rule_layer_index=LayerIndex(0)),
        )
    assert exc_info.value.rule_id == "R-08"

    # INTERMEDIATE with transfer=None violates R-08
    with pytest.raises(HierarchyRuleViolationError) as exc_info2:
        Node(
            node_id=NodeIdentifier("N-200"),
            name="مرکز پژوهشی",
            layer_index=LayerIndex(2),
            parent_node_id=NodeIdentifier("N-100"),
            activity_domain="پژوهش",
            boundary_type=BoundaryType.INTERMEDIATE,
            transfer=None,
        )
    assert exc_info2.value.rule_id == "R-08"


def test_phase6_node_path_and_leaf_boundary_semantics() -> None:
    from offline_rag.domain.organization import NodePath
    from offline_rag.domain.shared import InvalidValueObjectError

    path = NodePath(
        (NodeIdentifier("N-000"), NodeIdentifier("N-100"), NodeIdentifier("N-200"))
    )
    assert path.root_node_id == NodeIdentifier("N-000")
    assert path.target_node_id == NodeIdentifier("N-200")
    assert path.depth == 2
    assert path.contains("N-100") is True
    assert str(path) == "N-000/N-100/N-200"

    with pytest.raises(InvalidValueObjectError):
        NodePath(())
    with pytest.raises(InvalidValueObjectError):
        NodePath((NodeIdentifier("N-000"), NodeIdentifier("N-000")))


def test_phase6_hierarchy_application_workflows_and_leaf_transition() -> None:
    from offline_rag.application import HierarchyApplicationService

    uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    svc = HierarchyApplicationService(uow)

    # 1. Layer membership query
    layer3, members3 = svc.get_layer_membership(LayerIndex(3))
    assert layer3.name == "پروژه‌ها، تیم‌ها و گره‌های اجرایی"
    assert {str(m.node_id) for m in members3} == {"N-300", "N-301"}

    # 2. Ancestry path and subtree traversal
    ancestry = svc.get_node_ancestry_path(NodeIdentifier("N-301"))
    assert str(ancestry) == "N-000/N-100/N-200/N-301"
    assert ancestry.depth == 3

    subtree_n200 = svc.list_subtree_nodes(NodeIdentifier("N-200"))
    assert [str(n.node_id) for n in subtree_n200] == ["N-300", "N-301", "N-400"]

    # 3. Effective transfer rule resolution (merging node extra fields & excluded topics)
    eff_rule = svc.get_effective_transfer_rule(NodeIdentifier("N-300"))
    assert eff_rule.target_layer_index == LayerIndex(2)
    assert "methods" in eff_rule.required_fields
    assert "test_notes" in eff_rule.required_fields

    # 4. Node update and terminal LEAF boundary transition (R-04 enforcement)
    # N-200 has children -> cannot become LEAF
    with pytest.raises(HierarchyRuleViolationError) as exc_info:
        svc.mark_node_as_leaf(NodeIdentifier("N-200"))
    assert exc_info.value.rule_id == "R-04"

    # N-300 has no children -> can be updated and marked as LEAF
    updated_n300 = svc.update_node(
        NodeIdentifier("N-300"),
        name="تیم پروژه پ (بازنگری‌شده)",
        activity_domain="پیاده‌سازی هسته RAG آفلاین",
        boundary_type=BoundaryType.LEAF,
        attributes={"team_size": "6", "location": "سایت الف"},
    )
    assert updated_n300.is_leaf is True
    assert updated_n300.tracks_internal_substructure is False
    assert updated_n300.can_have_children is False
    assert updated_n300.can_transfer_upward is True
    assert updated_n300.attributes["team_size"] == "6"

    # Once N-300 is LEAF, registering a child under N-300 must fail with R-04
    with pytest.raises(HierarchyRuleViolationError) as exc_info2:
        svc.register_node(
            Node(
                node_id=NodeIdentifier("N-402"),
                name="آرشیو غیرمجاز زیر برگ",
                layer_index=LayerIndex(4),
                parent_node_id=NodeIdentifier("N-300"),
                activity_domain="مخزن",
                boundary_type=BoundaryType.KNOWLEDGE_SOURCE,
                transfer=None,
            )
        )
    assert exc_info2.value.rule_id == "R-04"


def test_phase6_layer_transfer_rule_topics_and_node_overrides() -> None:
    from offline_rag.domain.shared import InvalidValueObjectError

    # Overlapping required and excluded topics in LayerTransferRule is rejected
    with pytest.raises(InvalidValueObjectError):
        LayerTransferRule(
            target_layer_index=LayerIndex(1),
            detail_level=TransferDetailLevel("managerial"),
            required_fields=("project_status",),
            max_length=4000,
            required_topics=("security", "budget"),
            excluded_topics=("budget",),
        )

    base_rule = LayerTransferRule(
        target_layer_index=LayerIndex(1),
        detail_level=TransferDetailLevel("managerial"),
        required_fields=("project_status",),
        max_length=4000,
        required_topics=("security", "raw_logs"),
        excluded_topics=("internal_drafts",),
    )
    node = Node(
        node_id=NodeIdentifier("N-205"),
        name="واحد مهندسی ج",
        layer_index=LayerIndex(2),
        parent_node_id=NodeIdentifier("N-100"),
        activity_domain="مهندسی نرم‌افزار",
        boundary_type=BoundaryType.INTERMEDIATE,
        transfer=NodeTransferConfig(
            rule_layer_index=LayerIndex(1),
            extra_required_fields=("architecture_risks",),
            excluded_topics=("raw_logs",),
        ),
    )
    merged = node.resolve_effective_transfer_rule(base_rule)
    assert merged.required_fields == ("project_status", "architecture_risks")
    assert merged.required_topics == ("security",)
    assert merged.excluded_topics == ("internal_drafts", "raw_logs")

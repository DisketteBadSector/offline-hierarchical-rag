from __future__ import annotations

MIGRATION_001_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS domain_events_outbox (
        event_id TEXT PRIMARY KEY,
        aggregate_type TEXT NOT NULL,
        aggregate_id TEXT NOT NULL,
        event_name TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        occurred_at TEXT NOT NULL,
        published INTEGER NOT NULL DEFAULT 0 CHECK(published IN (0, 1))
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_outbox_unpublished
        ON domain_events_outbox (published, occurred_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS layers (
        layer_index INTEGER PRIMARY KEY CHECK(layer_index BETWEEN 0 AND 4),
        name TEXT NOT NULL,
        description TEXT NOT NULL,
        required INTEGER NOT NULL CHECK(required IN (0, 1))
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS layer_transfer_rules (
        target_layer_index INTEGER PRIMARY KEY CHECK(target_layer_index BETWEEN 0 AND 4),
        detail_level TEXT NOT NULL,
        required_fields_json TEXT NOT NULL,
        max_length INTEGER NOT NULL CHECK(max_length > 0),
        min_acceptable_score REAL NOT NULL,
        max_possible_score REAL NOT NULL,
        usage_scope TEXT NOT NULL,
        required_topics_json TEXT NOT NULL,
        excluded_topics_json TEXT NOT NULL,
        preferred_output_format TEXT NOT NULL,
        citation_requirement TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS nodes (
        node_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        layer_index INTEGER NOT NULL CHECK(layer_index BETWEEN 0 AND 4),
        parent_node_id TEXT,
        activity_domain TEXT NOT NULL,
        boundary_type TEXT NOT NULL CHECK(boundary_type IN ('ROOT', 'INTERMEDIATE', 'LEAF', 'KNOWLEDGE_SOURCE')),
        confidentiality TEXT NOT NULL CHECK(confidentiality IN ('public', 'internal', 'restricted', 'confidential')),
        transfer_json TEXT,
        attributes_json TEXT NOT NULL,
        FOREIGN KEY (layer_index) REFERENCES layers(layer_index),
        FOREIGN KEY (parent_node_id) REFERENCES nodes(node_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_nodes_parent
        ON nodes (parent_node_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_nodes_layer
        ON nodes (layer_index)
    """,
    """
    CREATE TABLE IF NOT EXISTS file_artifacts (
        artifact_id TEXT PRIMARY KEY,
        node_id TEXT NOT NULL,
        item_id TEXT,
        version_tag TEXT,
        storage_key TEXT NOT NULL UNIQUE,
        sha256 TEXT NOT NULL,
        byte_size INTEGER NOT NULL CHECK(byte_size >= 0),
        created_at TEXT NOT NULL,
        FOREIGN KEY (node_id) REFERENCES nodes(node_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_file_artifacts_node
        ON file_artifacts (node_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS knowledge_items (
        item_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        owner_node_id TEXT NOT NULL,
        confidentiality TEXT NOT NULL CHECK(confidentiality IN ('public', 'internal', 'restricted', 'confidential')),
        usage_domain TEXT NOT NULL,
        allow_upward_transfer INTEGER NOT NULL CHECK(allow_upward_transfer IN (0, 1)),
        allowed_layers_json TEXT NOT NULL,
        metadata_json TEXT NOT NULL,
        document_format TEXT NOT NULL,
        source_path TEXT,
        requires_lvm INTEGER NOT NULL CHECK(requires_lvm IN (0, 1)),
        lvm_notes TEXT,
        active_version_tag TEXT NOT NULL,
        active_content_hash TEXT NOT NULL,
        FOREIGN KEY (owner_node_id) REFERENCES nodes(node_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_knowledge_items_node
        ON knowledge_items (owner_node_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_knowledge_items_hash
        ON knowledge_items (active_content_hash)
    """,
    """
    CREATE TABLE IF NOT EXISTS knowledge_versions (
        version_id TEXT PRIMARY KEY,
        item_id TEXT NOT NULL,
        sequence_number INTEGER NOT NULL CHECK(sequence_number >= 1),
        version_tag TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        change_reason TEXT NOT NULL,
        metadata_json TEXT NOT NULL,
        previous_version_tag TEXT,
        is_active INTEGER NOT NULL CHECK(is_active IN (0, 1)),
        diff_summary TEXT,
        created_at TEXT NOT NULL,
        UNIQUE(item_id, sequence_number),
        FOREIGN KEY (item_id) REFERENCES knowledge_items(item_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS ux_knowledge_versions_active
        ON knowledge_versions(item_id) WHERE is_active = 1
    """,
    """
    CREATE TABLE IF NOT EXISTS knowledge_chunks (
        chunk_id TEXT PRIMARY KEY,
        source_item_id TEXT NOT NULL,
        version_id TEXT NOT NULL,
        version_seq INTEGER NOT NULL,
        version_tag TEXT NOT NULL,
        sequence_index INTEGER NOT NULL CHECK(sequence_index >= 0),
        node_id TEXT NOT NULL,
        confidentiality TEXT NOT NULL CHECK(confidentiality IN ('public', 'internal', 'restricted', 'confidential')),
        domain TEXT NOT NULL,
        text TEXT NOT NULL,
        normalized_text TEXT NOT NULL,
        inherited_metadata_json TEXT NOT NULL,
        source_reference_json TEXT NOT NULL,
        context_boundary_start INTEGER NOT NULL,
        context_boundary_end INTEGER NOT NULL,
        is_active INTEGER NOT NULL CHECK(is_active IN (0, 1)),
        UNIQUE(version_id, sequence_index),
        FOREIGN KEY (source_item_id) REFERENCES knowledge_items(item_id) ON DELETE CASCADE,
        FOREIGN KEY (version_id) REFERENCES knowledge_versions(version_id) ON DELETE CASCADE,
        FOREIGN KEY (node_id) REFERENCES nodes(node_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunks_node_active
        ON knowledge_chunks (node_id, is_active)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunks_item
        ON knowledge_chunks (source_item_id)
    """,
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_chunks_fts USING fts5(
        chunk_id UNINDEXED,
        item_id UNINDEXED,
        owner_node_id UNINDEXED,
        normalized_text,
        tokenize='unicode61'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chunk_vectors (
        chunk_id TEXT PRIMARY KEY,
        item_id TEXT NOT NULL,
        owner_node_id TEXT NOT NULL,
        confidentiality TEXT NOT NULL CHECK(confidentiality IN ('public', 'internal', 'restricted', 'confidential')),
        domain TEXT NOT NULL,
        model_id TEXT NOT NULL,
        embedding_dim INTEGER NOT NULL CHECK(embedding_dim > 0),
        vector_blob BLOB NOT NULL,
        l2_norm REAL NOT NULL,
        FOREIGN KEY (chunk_id) REFERENCES knowledge_chunks(chunk_id) ON DELETE CASCADE,
        FOREIGN KEY (item_id) REFERENCES knowledge_items(item_id) ON DELETE CASCADE,
        FOREIGN KEY (owner_node_id) REFERENCES nodes(node_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunk_vectors_item
        ON chunk_vectors (item_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunk_vectors_node_conf
        ON chunk_vectors (owner_node_id, confidentiality, domain)
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_knowledge_chunks_deactivate
    AFTER UPDATE OF is_active ON knowledge_chunks
    WHEN NEW.is_active = 0
    BEGIN
        DELETE FROM chunk_vectors WHERE chunk_id = NEW.chunk_id;
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_chunk_vectors_ad
    AFTER DELETE ON chunk_vectors
    BEGIN
        DELETE FROM knowledge_chunks_fts WHERE chunk_id = OLD.chunk_id;
    END
    """,
    """
    CREATE TABLE IF NOT EXISTS duplicate_detections (
        detection_id TEXT PRIMARY KEY,
        node_id TEXT NOT NULL,
        candidate_item_id TEXT,
        query_content_hash TEXT NOT NULL,
        is_exact_duplicate INTEGER NOT NULL CHECK(is_exact_duplicate IN (0, 1)),
        has_any_duplicate INTEGER NOT NULL DEFAULT 0 CHECK(has_any_duplicate IN (0, 1)),
        matches_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (node_id) REFERENCES nodes(node_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_dup_detections_node_hash
        ON duplicate_detections (node_id, query_content_hash)
    """,
    """
    CREATE TABLE IF NOT EXISTS rag_runs (
        run_id TEXT PRIMARY KEY,
        requesting_node_id TEXT NOT NULL,
        query_text TEXT NOT NULL,
        allowed_nodes_json TEXT NOT NULL,
        retrieved_citations_json TEXT NOT NULL,
        answer_text TEXT NOT NULL,
        uncertainty_declared INTEGER NOT NULL CHECK(uncertainty_declared IN (0, 1)),
        uncertainty_reason TEXT,
        suggested_issue_ids_json TEXT NOT NULL DEFAULT '[]',
        suggested_executor_ids_json TEXT NOT NULL DEFAULT '[]',
        created_at TEXT NOT NULL,
        FOREIGN KEY (requesting_node_id) REFERENCES nodes(node_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_rag_runs_node
        ON rag_runs (requesting_node_id, created_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS issues (
        issue_id TEXT PRIMARY KEY,
        node_id TEXT NOT NULL,
        title TEXT NOT NULL,
        description TEXT NOT NULL,
        metadata_json TEXT NOT NULL,
        status TEXT NOT NULL,
        priority TEXT NOT NULL CHECK(priority IN ('low', 'medium', 'high', 'critical')),
        progress REAL NOT NULL CHECK(progress BETWEEN 0.0 AND 100.0),
        proposed_solution TEXT,
        created_at TEXT,
        updated_at TEXT,
        FOREIGN KEY (node_id) REFERENCES nodes(node_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_issues_node_status
        ON issues (node_id, status)
    """,
    """
    CREATE TABLE IF NOT EXISTS sub_issues (
        sub_issue_id TEXT PRIMARY KEY,
        parent_issue_id TEXT NOT NULL,
        title TEXT NOT NULL,
        description TEXT NOT NULL,
        relative_order INTEGER NOT NULL CHECK(relative_order >= 1),
        status TEXT NOT NULL,
        progress REAL NOT NULL CHECK(progress BETWEEN 0.0 AND 100.0),
        dependency_ids_json TEXT NOT NULL,
        metadata_json TEXT,
        linked_knowledge_ids_json TEXT NOT NULL,
        candidate_executor_ids_json TEXT NOT NULL,
        proposed_solution TEXT,
        UNIQUE(parent_issue_id, relative_order),
        FOREIGN KEY (parent_issue_id) REFERENCES issues(issue_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_sub_issues_parent
        ON sub_issues (parent_issue_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS projects (
        project_id TEXT PRIMARY KEY,
        owner_node_id TEXT NOT NULL,
        name TEXT NOT NULL,
        domain TEXT NOT NULL,
        status TEXT NOT NULL,
        payload_json TEXT NOT NULL DEFAULT '{}',
        related_issue_ids_json TEXT NOT NULL DEFAULT '[]',
        related_executor_ids_json TEXT NOT NULL DEFAULT '[]',
        related_knowledge_ids_json TEXT NOT NULL DEFAULT '[]',
        related_rfp_ids_json TEXT NOT NULL DEFAULT '[]',
        created_at TEXT NOT NULL,
        updated_at TEXT,
        FOREIGN KEY (owner_node_id) REFERENCES nodes(node_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_projects_node_status
        ON projects (owner_node_id, status)
    """,
    """
    CREATE TABLE IF NOT EXISTS research_gaps (
        gap_id TEXT PRIMARY KEY,
        node_id TEXT NOT NULL,
        related_issue_id TEXT,
        related_project_id TEXT,
        title TEXT NOT NULL,
        severity TEXT NOT NULL,
        reason TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'open',
        priority_score REAL NOT NULL DEFAULT 0.0,
        evidence_references_json TEXT NOT NULL DEFAULT '[]',
        created_at TEXT NOT NULL,
        FOREIGN KEY (node_id) REFERENCES nodes(node_id),
        FOREIGN KEY (related_issue_id) REFERENCES issues(issue_id) ON DELETE SET NULL,
        FOREIGN KEY (related_project_id) REFERENCES projects(project_id) ON DELETE SET NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_research_gaps_node_status
        ON research_gaps (node_id, status)
    """,
    """
    CREATE TABLE IF NOT EXISTS executors (
        executor_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        node_id TEXT NOT NULL,
        organizational_role TEXT NOT NULL,
        expertise_domains_json TEXT NOT NULL,
        past_project_ids_json TEXT NOT NULL,
        authored_knowledge_ids_json TEXT NOT NULL,
        availability_status TEXT NOT NULL,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        FOREIGN KEY (node_id) REFERENCES nodes(node_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_executors_node
        ON executors (node_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS ike_relationships (
        relationship_id TEXT PRIMARY KEY,
        node_id TEXT NOT NULL,
        relationship_type TEXT NOT NULL,
        source_entity_id TEXT NOT NULL,
        target_entity_id TEXT NOT NULL,
        confidence REAL NOT NULL CHECK(confidence BETWEEN 0.0 AND 1.0),
        created_in_version_seq INTEGER NOT NULL DEFAULT 1 CHECK(created_in_version_seq >= 1),
        created_in_version_tag TEXT NOT NULL,
        evidence_reference TEXT NOT NULL,
        FOREIGN KEY (node_id) REFERENCES nodes(node_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ike_node_type
        ON ike_relationships (node_id, relationship_type)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ike_source
        ON ike_relationships (source_entity_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ike_target
        ON ike_relationships (target_entity_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS transfer_packages (
        package_id TEXT PRIMARY KEY,
        source_node_id TEXT NOT NULL,
        target_parent_node_id TEXT NOT NULL,
        target_layer_index INTEGER NOT NULL CHECK(target_layer_index BETWEEN 0 AND 4),
        detail_level TEXT NOT NULL,
        version_seq INTEGER NOT NULL CHECK(version_seq >= 1),
        version_tag TEXT NOT NULL,
        reporting_phase TEXT NOT NULL,
        payload_sections_json TEXT NOT NULL,
        source_references_json TEXT NOT NULL,
        ai_improvement_suggestions_json TEXT NOT NULL DEFAULT '[]',
        status TEXT NOT NULL,
        judge_score_json TEXT,
        previous_accepted_package_id TEXT,
        created_at TEXT NOT NULL,
        UNIQUE(source_node_id, version_seq),
        FOREIGN KEY (source_node_id) REFERENCES nodes(node_id),
        FOREIGN KEY (target_parent_node_id) REFERENCES nodes(node_id),
        FOREIGN KEY (previous_accepted_package_id) REFERENCES transfer_packages(package_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_transfer_pkgs_node_status
        ON transfer_packages (source_node_id, status, version_seq DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS cyclic_processing_runs (
        run_id TEXT PRIMARY KEY,
        node_id TEXT NOT NULL,
        trigger_type TEXT NOT NULL,
        status TEXT NOT NULL,
        produced_package_id TEXT,
        summary_json TEXT NOT NULL DEFAULT '{}',
        started_at TEXT NOT NULL,
        finished_at TEXT,
        FOREIGN KEY (node_id) REFERENCES nodes(node_id),
        FOREIGN KEY (produced_package_id) REFERENCES transfer_packages(package_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_cyclic_runs_node
        ON cyclic_processing_runs (node_id, started_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS transfer_delivery_logs (
        delivery_id TEXT PRIMARY KEY,
        requesting_parent_node_id TEXT NOT NULL,
        child_node_id TEXT NOT NULL,
        delivered_package_id TEXT NOT NULL,
        rejected_latest_package_id TEXT,
        used_fallback INTEGER NOT NULL CHECK(used_fallback IN (0, 1)),
        warning_message TEXT,
        delivered_at TEXT NOT NULL,
        FOREIGN KEY (requesting_parent_node_id) REFERENCES nodes(node_id),
        FOREIGN KEY (child_node_id) REFERENCES nodes(node_id),
        FOREIGN KEY (delivered_package_id) REFERENCES transfer_packages(package_id),
        FOREIGN KEY (rejected_latest_package_id) REFERENCES transfer_packages(package_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_delivery_logs_child
        ON transfer_delivery_logs (child_node_id, delivered_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS judge_rubrics (
        rubric_id TEXT PRIMARY KEY,
        task_category TEXT,
        expected_total_ceiling REAL NOT NULL CHECK(expected_total_ceiling > 0),
        min_acceptable_score REAL NOT NULL DEFAULT 18.0,
        criteria_json TEXT NOT NULL,
        created_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS judge_scores (
        score_id TEXT PRIMARY KEY,
        target_artifact_id TEXT NOT NULL,
        target_type TEXT NOT NULL DEFAULT 'transfer_package',
        rubric_id TEXT,
        node_id TEXT,
        total_score REAL NOT NULL,
        passed INTEGER NOT NULL CHECK(passed IN (0, 1)),
        explanation TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        created_at TEXT,
        FOREIGN KEY (node_id) REFERENCES nodes(node_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_judge_scores_target
        ON judge_scores (target_artifact_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS evaluation_benchmarks (
        benchmark_id TEXT PRIMARY KEY,
        node_id TEXT,
        task_category TEXT NOT NULL,
        model_id TEXT NOT NULL,
        prompt_id TEXT NOT NULL,
        prompt_version TEXT NOT NULL DEFAULT '1.0.0',
        rubric_id TEXT,
        metrics_json TEXT NOT NULL,
        notes TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        FOREIGN KEY (node_id) REFERENCES nodes(node_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_eval_benchmarks_task_model
        ON evaluation_benchmarks (task_category, model_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS rfps (
        rfp_id TEXT PRIMARY KEY,
        node_id TEXT NOT NULL,
        origin_issue_id TEXT NOT NULL,
        knowledge_item_id TEXT,
        title TEXT NOT NULL,
        problem_statement TEXT NOT NULL,
        scope TEXT NOT NULL,
        technical_requirements_json TEXT NOT NULL,
        expected_deliverables_json TEXT NOT NULL,
        evaluation_criteria_json TEXT NOT NULL,
        constraints_json TEXT NOT NULL,
        required_expertise_json TEXT NOT NULL,
        research_gaps_json TEXT NOT NULL,
        expected_documents_json TEXT NOT NULL DEFAULT '[]',
        created_at TEXT,
        FOREIGN KEY (node_id) REFERENCES nodes(node_id),
        FOREIGN KEY (origin_issue_id) REFERENCES issues(issue_id),
        FOREIGN KEY (knowledge_item_id) REFERENCES knowledge_items(item_id) ON DELETE SET NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_rfps_node
        ON rfps (node_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_rfps_issue
        ON rfps (origin_issue_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS proposals (
        proposal_id TEXT PRIMARY KEY,
        rfp_id TEXT NOT NULL,
        proposer_name TEXT NOT NULL,
        proposed_methodology TEXT NOT NULL,
        technical_summary TEXT NOT NULL,
        meets_mandatory_requirements INTEGER NOT NULL CHECK(meets_mandatory_requirements IN (0, 1)),
        evaluation_score REAL,
        status TEXT NOT NULL,
        FOREIGN KEY (rfp_id) REFERENCES rfps(rfp_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_proposals_rfp
        ON proposals (rfp_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS feedback_reports (
        feedback_id TEXT PRIMARY KEY,
        proposal_id TEXT UNIQUE NOT NULL,
        rfp_id TEXT NOT NULL,
        strengths_json TEXT NOT NULL,
        weaknesses_json TEXT NOT NULL,
        missing_requirements_json TEXT NOT NULL,
        technical_risks_json TEXT NOT NULL,
        ambiguous_assumptions_json TEXT NOT NULL DEFAULT '[]',
        clarifications_needed_json TEXT NOT NULL DEFAULT '[]',
        suggested_score REAL NOT NULL,
        recommendation TEXT NOT NULL,
        criterion_references_json TEXT NOT NULL,
        FOREIGN KEY (proposal_id) REFERENCES proposals(proposal_id) ON DELETE CASCADE,
        FOREIGN KEY (rfp_id) REFERENCES rfps(rfp_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS offline_models (
        model_id TEXT PRIMARY KEY,
        role TEXT NOT NULL CHECK(role IN ('embedding', 'llm', 'lvm')),
        provider_endpoint TEXT NOT NULL,
        context_window INTEGER NOT NULL CHECK(context_window > 0),
        max_output_tokens INTEGER NOT NULL CHECK(max_output_tokens > 0),
        temperature_default REAL NOT NULL,
        supported_tasks_json TEXT NOT NULL,
        hardware_constraints_json TEXT NOT NULL,
        source_name TEXT NOT NULL,
        weights_format TEXT NOT NULL,
        local_weights_path TEXT NOT NULL,
        evaluation_notes TEXT NOT NULL DEFAULT ''
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS prompt_templates (
        prompt_id TEXT NOT NULL,
        version_tag TEXT NOT NULL,
        version_seq INTEGER NOT NULL CHECK(version_seq >= 1),
        task_type TEXT NOT NULL,
        is_active INTEGER NOT NULL CHECK(is_active IN (0, 1)),
        last_updated TEXT NOT NULL,
        target_model_id TEXT NOT NULL,
        system_template TEXT NOT NULL,
        user_template TEXT NOT NULL,
        required_variables_json TEXT NOT NULL,
        expected_output_format_json TEXT NOT NULL,
        citation_policy TEXT NOT NULL,
        judge_rubric_id TEXT NOT NULL,
        history_json TEXT NOT NULL,
        PRIMARY KEY (prompt_id, version_tag)
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS ux_prompt_templates_active
        ON prompt_templates(prompt_id) WHERE is_active = 1
    """,
)

MIGRATION_002_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TRIGGER IF NOT EXISTS trg_knowledge_chunks_ad
    AFTER DELETE ON knowledge_chunks
    BEGIN
        DELETE FROM knowledge_chunks_fts WHERE chunk_id = OLD.chunk_id;
    END
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunk_vectors_node_model
        ON chunk_vectors (owner_node_id, model_id, confidentiality, domain)
    """,
    """
    ALTER TABLE ike_relationships
        ADD COLUMN source_entity_type TEXT NOT NULL DEFAULT ''
    """,
    """
    ALTER TABLE ike_relationships
        ADD COLUMN target_entity_type TEXT NOT NULL DEFAULT ''
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS ux_ike_unique_edge
        ON ike_relationships (node_id, relationship_type, source_entity_id, target_entity_id)
    """,
    """
    ALTER TABLE executors
        ADD COLUMN executor_type TEXT NOT NULL DEFAULT 'individual'
    """,
    """
    ALTER TABLE executors
        ADD COLUMN technical_tags_json TEXT NOT NULL DEFAULT '[]'
    """,
    """
    ALTER TABLE executors
        ADD COLUMN past_issue_ids_json TEXT NOT NULL DEFAULT '[]'
    """,
    """
    ALTER TABLE rag_runs
        ADD COLUMN model_id TEXT
    """,
    """
    ALTER TABLE rag_runs
        ADD COLUMN prompt_id TEXT
    """,
    """
    ALTER TABLE rag_runs
        ADD COLUMN prompt_version TEXT
    """,
    """
    ALTER TABLE proposals
        ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}'
    """,
    """
    ALTER TABLE proposals
        ADD COLUMN criterion_scores_json TEXT NOT NULL DEFAULT '{}'
    """,
    """
    ALTER TABLE proposals
        ADD COLUMN created_at TEXT
    """,
)

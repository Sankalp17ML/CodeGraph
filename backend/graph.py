"""NetworkX-based code relationship graph with typed edges, provenance, and bounded expansion."""

import json
import logging
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx

from chunker import ChunkMetadata, ChunkType, CodeChunk
from database import Storage

logger = logging.getLogger(__name__)


def _safe_json_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str) and val.strip():
        try:
            parsed = json.loads(val)
            return [str(x) for x in parsed] if isinstance(parsed, list) else []
        except Exception:
            return []
    return []


def _safe_json_dict(val: Any) -> dict[str, Any]:
    if isinstance(val, dict):
        return val
    if isinstance(val, str) and val.strip():
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def storage_rows_to_chunks(chunks_data: list[dict[str, Any]]) -> list[CodeChunk]:
    """Convert SQLite chunk rows back into typed CodeChunk instances."""
    chunks: list[CodeChunk] = []
    for c in chunks_data:
        metadata = ChunkMetadata(
            repository_id=c["repository_id"],
            revision_id=c["revision_id"],
            file_path=c["file_path"],
            language=c["language"],
            symbol_name=c.get("symbol_name"),
            symbol_type=c.get("symbol_type"),
            chunk_type=ChunkType(c["chunk_type"]),
            line_start=int(c["line_start"]),
            line_end=int(c["line_end"]),
            parent_chunk_id=c.get("parent_chunk_id"),
            parent_class=c.get("parent_class"),
            child_chunk_ids=_safe_json_list(c.get("child_chunk_ids")),
            import_edges=_safe_json_list(c.get("import_edges")),
            call_edges=_safe_json_list(c.get("call_edges")),
            docstring=c.get("docstring"),
            extra=_safe_json_dict(c.get("extra")),
        )
        chunks.append(CodeChunk(id=c["id"], content=c["content"], metadata=metadata))
    return chunks


@dataclass(frozen=True)
class ExpandedNode:
    chunk_id: str
    hop: int
    via_node_id: str
    edge_type: str
    confidence: float
    provenance: str


class CodeGraph:
    """Directed relationship graph over code chunks with provenance/confidence metadata."""

    def __init__(self) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()

    def add_chunks(self, chunks: list[CodeChunk]) -> None:
        ordered_chunks = sorted(chunks, key=lambda c: c.id)
        module_by_symbol: dict[str, CodeChunk] = {}
        module_by_file: dict[str, CodeChunk] = {}
        classes_by_name: dict[str, list[CodeChunk]] = {}
        callables_by_name: dict[str, list[CodeChunk]] = {}

        for chunk in ordered_chunks:
            self.graph.add_node(
                chunk.id,
                chunk_type=chunk.metadata.chunk_type.value,
                symbol_name=chunk.metadata.symbol_name,
                symbol_type=chunk.metadata.symbol_type,
                file_path=chunk.metadata.file_path,
                language=chunk.metadata.language,
                line_start=chunk.metadata.line_start,
                line_end=chunk.metadata.line_end,
                is_test=bool(chunk.metadata.extra.get("is_test", False)),
                content=chunk.content,
            )
            if chunk.metadata.chunk_type == ChunkType.MODULE:
                if chunk.metadata.symbol_name:
                    module_by_symbol[chunk.metadata.symbol_name] = chunk
                module_by_file[chunk.metadata.file_path] = chunk
            elif chunk.metadata.chunk_type == ChunkType.CLASS and chunk.metadata.symbol_name:
                classes_by_name.setdefault(chunk.metadata.symbol_name, []).append(chunk)
                callables_by_name.setdefault(chunk.metadata.symbol_name, []).append(chunk)
            elif chunk.metadata.chunk_type in (ChunkType.FUNCTION, ChunkType.METHOD):
                if chunk.metadata.symbol_name:
                    callables_by_name.setdefault(chunk.metadata.symbol_name, []).append(chunk)

        for chunk in ordered_chunks:
            if chunk.metadata.parent_chunk_id and chunk.metadata.parent_chunk_id in self.graph:
                self._add_edge(
                    chunk.metadata.parent_chunk_id, chunk.id, "CONTAINS", 1.0, "ast_parent_child"
                )
            elif (
                chunk.metadata.chunk_type in (ChunkType.CLASS, ChunkType.FUNCTION)
                and chunk.metadata.file_path in module_by_file
            ):
                mod_chunk = module_by_file[chunk.metadata.file_path]
                if mod_chunk.id != chunk.id:
                    self._add_edge(mod_chunk.id, chunk.id, "CONTAINS", 1.0, "ast_module_symbol")

        imported_files_by_file: dict[str, set[str]] = {}
        for chunk in ordered_chunks:
            if chunk.metadata.chunk_type != ChunkType.MODULE:
                continue
            source_pkg = (
                chunk.metadata.symbol_name.rsplit(".", 1)[0]
                if chunk.metadata.symbol_name and "." in chunk.metadata.symbol_name
                else ""
            )
            for target_mod in sorted(set(chunk.metadata.import_edges)):
                resolved = self._resolve_module_target(target_mod, source_pkg, module_by_symbol)
                if resolved and resolved.id != chunk.id:
                    self._add_edge(chunk.id, resolved.id, "IMPORTS", 1.0, "ast_import")
                    imported_files_by_file.setdefault(chunk.metadata.file_path, set()).add(
                        resolved.metadata.file_path
                    )

        for chunk in ordered_chunks:
            if chunk.metadata.chunk_type != ChunkType.CLASS:
                continue
            bases = chunk.metadata.extra.get("bases", [])
            if not isinstance(bases, list):
                continue
            for base_expr in bases:
                base_name = str(base_expr).split("[", 1)[0].split(".")[-1].strip()
                target = self._pick_best_target(
                    chunk.metadata.file_path,
                    classes_by_name.get(base_name, []),
                    imported_files_by_file.get(chunk.metadata.file_path, set()),
                )
                if target and target.id != chunk.id:
                    self._add_edge(chunk.id, target.id, "INHERITS", 1.0, "ast_base_class")

        for chunk in ordered_chunks:
            if chunk.metadata.chunk_type not in (ChunkType.FUNCTION, ChunkType.METHOD):
                continue
            is_test_caller = bool(chunk.metadata.extra.get("is_test", False))
            imported_files = imported_files_by_file.get(chunk.metadata.file_path, set())

            for call_name in sorted(set(chunk.metadata.call_edges)):
                bare_name = call_name.split(".")[-1]
                candidates = callables_by_name.get(bare_name, [])
                if not candidates:
                    continue
                target, confidence, provenance = self._resolve_call_target(
                    chunk.metadata.file_path, candidates, imported_files
                )
                if target and target.id != chunk.id:
                    self._add_edge(chunk.id, target.id, "CALLS", confidence, provenance)
                    if is_test_caller and not target.metadata.extra.get("is_test", False):
                        self._add_edge(
                            chunk.id,
                            target.id,
                            "TESTS",
                            min(confidence, 0.85),
                            "test_call_reference",
                        )

    def _add_edge(
        self, source: str, target: str, edge_type: str, confidence: float, provenance: str
    ) -> None:
        if self.graph.has_edge(source, target):
            existing = self.graph.get_edge_data(source, target)
            types = set(existing.get("edge_types", [existing.get("edge_type")]))
            types.add(edge_type)
            existing["edge_types"] = sorted(t for t in types if t)
            if confidence >= float(existing.get("confidence", 0.0)):
                existing["edge_type"] = edge_type
                existing["confidence"] = confidence
                existing["provenance"] = provenance
            return
        self.graph.add_edge(
            source,
            target,
            edge_type=edge_type,
            edge_types=[edge_type],
            confidence=confidence,
            provenance=provenance,
        )

    @staticmethod
    def _resolve_module_target(
        target_mod: str, source_pkg: str, module_by_symbol: dict[str, CodeChunk]
    ) -> CodeChunk | None:
        if target_mod in module_by_symbol:
            return module_by_symbol[target_mod]
        if source_pkg and f"{source_pkg}.{target_mod}" in module_by_symbol:
            return module_by_symbol[f"{source_pkg}.{target_mod}"]
        suffix_matches = [
            chunk
            for mod_name, chunk in sorted(module_by_symbol.items())
            if mod_name.endswith(f".{target_mod}")
        ]
        return suffix_matches[0] if len(suffix_matches) == 1 else None

    @staticmethod
    def _pick_best_target(
        source_file: str, candidates: list[CodeChunk], imported_files: set[str]
    ) -> CodeChunk | None:
        for cand in candidates:
            if cand.metadata.file_path == source_file:
                return cand
        for cand in candidates:
            if cand.metadata.file_path in imported_files:
                return cand
        return candidates[0] if len(candidates) == 1 else None

    @staticmethod
    def _resolve_call_target(
        source_file: str, candidates: list[CodeChunk], imported_files: set[str]
    ) -> tuple[CodeChunk | None, float, str]:
        for cand in candidates:
            if cand.metadata.file_path == source_file:
                return cand, 0.95, "ast_call_same_file"
        imported_matches = [c for c in candidates if c.metadata.file_path in imported_files]
        if len(imported_matches) == 1:
            return imported_matches[0], 0.9, "ast_call_imported"
        if len(candidates) == 1:
            return candidates[0], 0.65, "ast_call_unique_name_heuristic"
        return None, 0.0, ""

    def _edge_matches(self, data: dict[str, Any], edge_type: str | None) -> bool:
        if edge_type is None:
            return True
        wanted = edge_type.upper()
        edge_types = {str(t).upper() for t in data.get("edge_types", [])}
        return wanted == str(data.get("edge_type", "")).upper() or wanted in edge_types

    def get_neighbors(
        self, chunk_id: str, edge_type: str | None = None, direction: str = "both"
    ) -> list[str]:
        if chunk_id not in self.graph:
            return []
        neighbors: list[str] = []
        seen: set[str] = set()
        if direction in ("out", "both"):
            for _, target, data in sorted(self.graph.out_edges(chunk_id, data=True)):
                if self._edge_matches(data, edge_type) and target not in seen:
                    seen.add(target)
                    neighbors.append(target)
        if direction in ("in", "both"):
            for source, _, data in sorted(self.graph.in_edges(chunk_id, data=True)):
                if self._edge_matches(data, edge_type) and source not in seen:
                    seen.add(source)
                    neighbors.append(source)
        return neighbors

    def get_callers(self, chunk_id: str) -> list[str]:
        return self.get_neighbors(chunk_id, edge_type="CALLS", direction="in")

    def get_callees(self, chunk_id: str) -> list[str]:
        return self.get_neighbors(chunk_id, edge_type="CALLS", direction="out")

    def get_import_paths(self, source_id: str, target_id: str) -> list[list[str]]:
        if source_id not in self.graph or target_id not in self.graph:
            return []
        import_view = nx.DiGraph(
            (u, v) for u, v, d in self.graph.edges(data=True) if self._edge_matches(d, "IMPORTS")
        )
        if source_id not in import_view or target_id not in import_view:
            return []
        try:
            return list(nx.all_shortest_paths(import_view, source_id, target_id))
        except nx.NetworkXNoPath:
            return []

    def expand_bounded(
        self,
        seed_ids: list[str],
        max_hops: int = 2,
        max_nodes: int = 12,
        edge_types: set[str] | None = None,
    ) -> list[ExpandedNode]:
        if max_hops <= 0 or max_nodes <= 0:
            return []

        visited = set(seed_ids)
        queue: deque[tuple[str, int]] = deque((sid, 0) for sid in seed_ids if sid in self.graph)
        expanded: list[ExpandedNode] = []

        while queue and len(expanded) < max_nodes:
            node_id, hop = queue.popleft()
            if hop >= max_hops:
                continue

            candidates: list[tuple[float, str, str, float, str]] = []
            for _, target, data in self.graph.out_edges(node_id, data=True):
                etype = str(data.get("edge_type", ""))
                if edge_types and etype.upper() not in {t.upper() for t in edge_types}:
                    continue
                conf = float(data.get("confidence", 0.5))
                candidates.append((-conf, str(target), etype, conf, str(data.get("provenance", ""))))
            for source, _, data in self.graph.in_edges(node_id, data=True):
                etype = str(data.get("edge_type", ""))
                if edge_types and etype.upper() not in {t.upper() for t in edge_types}:
                    continue
                conf = float(data.get("confidence", 0.5))
                candidates.append((-conf, str(source), etype, conf, str(data.get("provenance", ""))))

            candidates.sort(key=lambda item: (item[0], item[1]))
            for _, neighbor_id, etype, conf, prov in candidates:
                if neighbor_id in visited:
                    continue
                visited.add(neighbor_id)
                expanded.append(
                    ExpandedNode(
                        chunk_id=neighbor_id,
                        hop=hop + 1,
                        via_node_id=node_id,
                        edge_type=etype,
                        confidence=conf,
                        provenance=prov,
                    )
                )
                queue.append((neighbor_id, hop + 1))
                if len(expanded) >= max_nodes:
                    break
        return expanded

    def get_related_chunks(self, chunk_id: str, max_hops: int = 2) -> list[str]:
        expanded = self.expand_bounded([chunk_id], max_hops=max_hops, max_nodes=100)
        return [item.chunk_id for item in expanded]

    def to_dict(self, include_content: bool = False) -> dict[str, Any]:
        nodes = []
        for node_id, data in sorted(self.graph.nodes(data=True), key=lambda item: item[0]):
            node_dict = {"id": node_id, **data}
            if not include_content:
                node_dict.pop("content", None)
            nodes.append(node_dict)
        edges = [
            {"source": u, "target": v, **data}
            for u, v, data in sorted(
                self.graph.edges(data=True), key=lambda item: (item[0], item[1])
            )
        ]
        return {"nodes": nodes, "edges": edges}

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(include_content=True), indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "CodeGraph":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        instance = cls()
        for node in payload.get("nodes", []):
            node_copy = dict(node)
            node_id = node_copy.pop("id")
            instance.graph.add_node(node_id, **node_copy)
        for edge in payload.get("edges", []):
            edge_copy = dict(edge)
            source = edge_copy.pop("source")
            target = edge_copy.pop("target")
            instance.graph.add_edge(source, target, **edge_copy)
        return instance


def build_code_graph(chunks: list[CodeChunk]) -> CodeGraph:
    graph = CodeGraph()
    graph.add_chunks(chunks)
    logger.info(
        "Built code graph: %d nodes, %d edges",
        graph.graph.number_of_nodes(),
        graph.graph.number_of_edges(),
    )
    return graph


def build_code_graph_from_storage(storage: Storage, repository_id: str) -> CodeGraph:
    chunks = storage_rows_to_chunks(storage.get_chunks_by_repository(repository_id))
    return build_code_graph(chunks)

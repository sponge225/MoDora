import ast
import logging
import time
from typing import Tuple, List

from modora.core.settings import Settings
from modora.core.domain import CCTree, RetrievalResult
from modora.core.infra.llm import AsyncLLMFactory
from modora.core.infra.pdf import PDFCropper
from modora.core.prompts import location_extraction_prompt
from modora.core.services.retrieve import (
    LocationRetriever,
    SemanticRetriever,
    VectorRetriever,
)

logger = logging.getLogger(__name__)


class QAService:
    """QA service class, responsible for coordinating retrieval, reasoning, and verification processes."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        qa_instance: str | None = None,
        retriever_instance: str | None = None,
        retriever_settings: Settings | None = None,
    ):
        self.settings = settings or Settings.load()
        self.retriever_settings = retriever_settings or self.settings

        # Use AsyncLLMFactory.create to properly handle local/remote switching based on instance_id
        self.qa_instance = qa_instance or self.settings.default_qa_model_instance
        self.remote_llm = AsyncLLMFactory.create(
            self.settings, instance_id=self.qa_instance
        )
        self.cropper = PDFCropper()
        self.semantic_retriever = SemanticRetriever(
            self.retriever_settings,
            instance_id=retriever_instance,
        )
        self.vector_retriever = (
            VectorRetriever(self.retriever_settings, instance_id=retriever_instance)
            if self.retriever_settings.enable_vector_search
            else None
        )
        self.location_retriever = LocationRetriever()

    def _trace_enabled(self) -> bool:
        return bool(getattr(self.settings, "query_trace_logging", True))

    def _build_evidence_doc_schema(
        self,
        tree: CCTree,
        result: RetrievalResult,
        source_path: str | dict[str, str],
    ) -> dict:
        """Build schema only for documents that contributed retrieved evidence."""
        schema_scope = getattr(self.settings, "qa_schema_scope", "evidence_docs")
        if schema_scope == "full_library":
            return tree.get_structure()

        if not isinstance(source_path, dict):
            return tree.get_structure()

        evidence_docs: list[str] = []
        seen: set[str] = set()

        for path in result.text_map.keys():
            parts = path.split("--")
            if len(parts) > 1:
                doc_name = parts[1]
                if doc_name in tree.root.children and doc_name not in seen:
                    evidence_docs.append(doc_name)
                    seen.add(doc_name)

        for loc in result.locations:
            doc_name = getattr(loc, "file_name", None)
            if doc_name in tree.root.children and doc_name not in seen:
                evidence_docs.append(doc_name)
                seen.add(doc_name)

        return {
            doc_name: tree.root.children[doc_name].get_structure()
            for doc_name in evidence_docs
        }

    async def aclose(self) -> None:
        clients = [
            self.remote_llm,
            getattr(self.semantic_retriever, "llm", None),
        ]
        if self.vector_retriever is not None:
            clients.extend(
                [
                    getattr(self.vector_retriever, "embedding_client", None),
                    getattr(self.vector_retriever, "rerank_client", None),
                ]
            )

        seen: set[int] = set()
        for client in clients:
            if client is None or id(client) in seen:
                continue
            seen.add(id(client))
            close = getattr(client, "aclose", None)
            if close is not None:
                await close()

    async def extract_location(self, query: str) -> Tuple[List[int], List[float]]:
        """Extracts location information (page numbers and coordinates) from the query string.

        Args:
            query: The search query string.

        Returns:
            A tuple containing a list of page numbers and a list of coordinate floats.
        """
        prompt = location_extraction_prompt.format(query=query)
        response = await self.remote_llm.generate_text(prompt)
        try:
            # Expected format: "Page: [<page1>, <page2>]; Position: [<row>, <column>]"
            page_numbers = response.split("Page:")[1].split(";")[0].strip()
            position = response.split("Position:")[1].strip()
            page_list = ast.literal_eval(page_numbers)
            position_vector = ast.literal_eval(position)
        except Exception as e:
            logger.warning(f"Error parsing location: {e}, Response: {response}")
            page_list = [-1]
            position_vector = [-1.0, -1.0]
        return page_list, position_vector

    def _format_retrieved_docs(
        self,
        result: RetrievalResult,
        file_names: list[str] | None = None,
        retriever_by_key: (
            dict[tuple[str | None, int], set[str]] | None
        ) = None,
    ) -> list[dict]:
        """Organizes retrieved evidence documents.

        Groups bboxes from the same page of the same file into a single evidence entry and deduplicates bboxes.
        """

        retriever_by_key = retriever_by_key or {}
        locations_by_file_page = (
            getattr(result, "locations_by_file_page", {}) or {}
        )
        locations_by_path = getattr(result, "locations_by_path", {}) or {}

        if locations_by_file_page:
            grouped_data: dict[tuple[str | None, int], dict] = {}
            for (fn, page), locs in locations_by_file_page.items():
                content = ""
                for path, text in result.text_map.items():
                    if fn and fn in path:
                        content = text
                        break
                    elif not fn:
                        content = text
                        break
                key = (fn, page)
                grouped_data[key] = {
                    "file_name": fn,
                    "page": page,
                    "content": content,
                    "bboxes": [],
                    "retrievers": sorted(list(retriever_by_key.get(key, set()))),
                }
                for loc in locs:
                    if loc.bbox and loc.bbox not in grouped_data[key]["bboxes"]:
                        grouped_data[key]["bboxes"].append(loc.bbox)
            return list(grouped_data.values())

        if locations_by_path:
            grouped_data: dict[tuple[str | None, int], dict] = {}
            for path, locs in locations_by_path.items():
                content = result.text_map.get(path, "")
                for loc in locs:
                    fn = loc.file_name
                    if not fn and file_names:
                        fn = file_names[0]
                    key = (fn, loc.page)
                    if key not in grouped_data:
                        grouped_data[key] = {
                            "file_name": fn,
                            "page": loc.page,
                            "content": content,
                            "bboxes": [],
                            "retrievers": sorted(
                                list(retriever_by_key.get(key, set()))
                            ),
                        }
                    if not grouped_data[key]["content"] and content:
                        grouped_data[key]["content"] = content
                    if loc.bbox and loc.bbox not in grouped_data[key]["bboxes"]:
                        grouped_data[key]["bboxes"].append(loc.bbox)
            return list(grouped_data.values())


        grouped_data: dict[tuple[str | None, int], dict] = {}
        for loc in result.locations:
            fn = loc.file_name
            if not fn and file_names:
                fn = file_names[0]
            key = (fn, loc.page)
            if key not in grouped_data:
                content = ""
                for path, text in result.text_map.items():
                    if fn and fn in path:
                        content = text
                        break
                    elif not fn:
                        content = text
                        break
                grouped_data[key] = {
                    "file_name": fn,
                    "page": loc.page,
                    "content": content,
                    "bboxes": [],
                    "retrievers": sorted(list(retriever_by_key.get(key, set()))),
                }
            if loc.bbox and loc.bbox not in grouped_data[key]["bboxes"]:
                grouped_data[key]["bboxes"].append(loc.bbox)
        return list(grouped_data.values())


    async def qa(
        self,
        tree: CCTree,
        query: str,
        source_path: str | dict[str, str],
    ) -> dict:
        """Executes the complete QA workflow: location extraction -> retrieval -> reasoning -> verification/fallback.

        Args:
            tree (CCTree): The concept tree.
            query (str): The user query.
            source_path (str | dict[str, str]): Path to the source document(s).

        Returns:
            dict: The QA response and trace information.
        """
        qa_t0 = time.monotonic()
        timing: dict[str, float] = {}
        trace_enabled = self._trace_enabled()
        if trace_enabled:
            logger.info(
                "qa service started "
                f"(query={query[:80]!r}, multi_doc={isinstance(source_path, dict)})",
                extra={
                    "query_preview": query[:80],
                    "multi_doc": isinstance(source_path, dict),
                },
            )
        stage_t0 = time.monotonic()
        page_list, position_vector = await self.extract_location(query)
        raw_elapsed_s = time.monotonic() - stage_t0
        timing["extract_location_s"] = raw_elapsed_s
        elapsed_s = round(raw_elapsed_s, 2)
        if trace_enabled:
            logger.info(
                "qa stage finished "
                f"(stage=extract_location, elapsed_s={elapsed_s}, "
                f"page_list={page_list}, position_vector={position_vector})",
                extra={
                    "stage": "extract_location",
                    "elapsed_s": elapsed_s,
                    "page_list": page_list,
                    "position_vector": position_vector,
                },
            )

        result = RetrievalResult()
        used_semantic_vector_retrieval = False

        # 1. Retrieval
        stage_t0 = time.monotonic()
        if -1 in page_list and position_vector == [-1.0, -1.0]:
            used_semantic_vector_retrieval = True
            semantic_result = await self.semantic_retriever.retrieve(
                tree, query, source_path
            )
            if self.vector_retriever:
                vector_result = await self.vector_retriever.retrieve(
                    tree, query, source_path
                )
            else:
                vector_result = RetrievalResult()
            result.update(semantic_result)
            result.update(vector_result)
            semantic_timing = getattr(semantic_result, "timing", {}) or {}
            vector_timing = getattr(vector_result, "timing", {}) or {}
        else:
            semantic_timing = {}
            vector_timing = {}
            # Location retrieval is defined for one PDF. In multi-document mode,
            # falling back to the first PDF gives incorrect page geometry.
            if isinstance(source_path, dict):
                logger.warning(
                    "Multi-doc mode does not support location retrieval; "
                    "falling back to semantic retrieval."
                )
                used_semantic_vector_retrieval = True
                semantic_result = await self.semantic_retriever.retrieve(
                    tree, query, source_path
                )
                if self.vector_retriever:
                    vector_result = await self.vector_retriever.retrieve(
                        tree, query, source_path
                    )
                else:
                    vector_result = RetrievalResult()
                result.update(semantic_result)
                result.update(vector_result)
                semantic_timing = getattr(semantic_result, "timing", {}) or {}
                vector_timing = getattr(vector_result, "timing", {}) or {}
            else:
                result = self.location_retriever.retrieve(
                    tree, page_list, position_vector, source_path
                )
        raw_elapsed_s = time.monotonic() - stage_t0
        timing["retrieve_s"] = raw_elapsed_s
        timing["semantic_retrieve_s"] = float(
            semantic_timing.get("semantic_retrieve_s", 0.0) or 0.0
        )
        timing["semantic_select_children_s"] = float(
            semantic_timing.get("select_children_s", 0.0) or 0.0
        )
        timing["semantic_relevance_s"] = float(
            semantic_timing.get("relevance_s", 0.0) or 0.0
        )
        timing["vector_retrieve_s"] = float(
            vector_timing.get("vector_retrieve_s", 0.0) or 0.0
        )
        timing["embedding_s"] = float(vector_timing.get("embedding_s", 0.0) or 0.0)
        timing["embedding_index_s"] = float(
            vector_timing.get("embedding_index_s", 0.0) or 0.0
        )
        timing["embedding_query_s"] = float(
            vector_timing.get("embedding_query_s", 0.0) or 0.0
        )
        elapsed_s = round(raw_elapsed_s, 2)
        if trace_enabled:
            logger.info(
                "qa stage finished "
                f"(stage=retrieve, elapsed_s={elapsed_s}, "
                f"locations={len(result.locations)}, text_segments={len(result.text_map)})",
                extra={
                    "stage": "retrieve",
                    "elapsed_s": elapsed_s,
                    "locations_count": len(result.locations),
                    "text_segments": len(result.text_map),
                },
            )

        # 2. Process results and reason
        include_schema = bool(
            getattr(self.settings, "qa_include_schema_in_reasoning", True)
        )
        if include_schema:
            stage_t0 = time.monotonic()
            schema = self._build_evidence_doc_schema(tree, result, source_path)
            raw_elapsed_s = time.monotonic() - stage_t0
            timing["schema_s"] = raw_elapsed_s
            elapsed_s = round(raw_elapsed_s, 2)
            if trace_enabled:
                logger.info(
                    "qa stage finished "
                    f"(stage=schema, elapsed_s={elapsed_s}, "
                    f"schema_docs={len(schema)})",
                    extra={
                        "stage": "schema",
                        "elapsed_s": elapsed_s,
                        "schema_docs": len(schema),
                    },
                )
        else:
            schema = {}
            timing["schema_s"] = 0.0
            if trace_enabled:
                logger.info(
                    "qa stage skipped (stage=schema, reason=disabled_by_config)",
                    extra={"stage": "schema", "skipped": True},
                )
        answer = "None"
        trace = [
            {
                "step": "extract_location",
                "page_list": page_list,
                "position_vector": position_vector,
            },
            {
                "step": "retrieve",
                "locations_count": len(result.locations),
                "semantic_locations_count": (
                    len(semantic_result.locations)
                    if -1 in page_list and position_vector == [-1.0, -1.0]
                    else 0
                ),
                "vector_locations_count": (
                    len(vector_result.locations)
                    if -1 in page_list and position_vector == [-1.0, -1.0]
                    else 0
                ),
            },
        ]

        file_names = list(source_path.keys()) if isinstance(source_path, dict) else None
        retriever_by_key: dict[tuple[str | None, int], set[str]] = {}

        def add_retriever_map(
            retrieval_result: RetrievalResult, retriever: str
        ) -> None:
            locations_by_path = getattr(retrieval_result, "locations_by_path", {}) or {}
            if locations_by_path:
                for path, locs in locations_by_path.items():
                    for loc in locs:
                        fn = loc.file_name
                        if not fn and file_names:
                            fn = file_names[0]
                        key = (fn, loc.page)
                        retriever_by_key.setdefault(key, set()).add(retriever)
            else:
                for loc in retrieval_result.locations:
                    fn = loc.file_name
                    if not fn and file_names:
                        fn = file_names[0]
                    key = (fn, loc.page)
                    retriever_by_key.setdefault(key, set()).add(retriever)

        visual_reasoning = bool(getattr(self.settings, "visual_reasoning", True))
        try:
            if result.locations or result.text_map:
                # Crop images based on precise locations
                stage_t0 = time.monotonic()
                if visual_reasoning:
                    images = self.cropper.crop_image(
                        source_path, result.locations, file_names=file_names
                    )
                else:
                    images = []
                raw_elapsed_s = time.monotonic() - stage_t0
                timing["crop_images_s"] = raw_elapsed_s
                elapsed_s = round(raw_elapsed_s, 2)
                if trace_enabled:
                    logger.info(
                        "qa stage finished "
                        f"(stage=crop_images, elapsed_s={elapsed_s}, "
                        f"locations={len(result.locations)}, images={len(images)})",
                        extra={
                            "stage": "crop_images",
                            "elapsed_s": elapsed_s,
                            "locations_count": len(result.locations),
                            "image_count": len(images),
                        },
                    )

                if trace_enabled:
                    logger.info(
                        f"Reasoning with {len(result.text_map)} text segments and {len(images)} images",
                        extra={
                            "text_keys": list(result.text_map.keys()),
                            "locations_count": len(result.locations),
                        },
                    )

                stage_t0 = time.monotonic()
                answer = await self.remote_llm.reason_retrieved(
                    query=query,
                    evidence=str(result.text_map),
                    images=images,
                    schema=str(schema) if include_schema else "",
                )
                raw_elapsed_s = time.monotonic() - stage_t0
                timing["reason_retrieved_s"] = raw_elapsed_s
                elapsed_s = round(raw_elapsed_s, 2)
                if trace_enabled:
                    logger.info(
                        "qa stage finished "
                        f"(stage=reason_retrieved, elapsed_s={elapsed_s}, "
                        f"answer_chars={len(answer or '')})",
                        extra={
                            "stage": "reason_retrieved",
                            "elapsed_s": elapsed_s,
                            "answer_chars": len(answer or ""),
                        },
                    )
            else:
                logger.warning("No retrieval results found, skipping normal reasoning")
                answer = "None"

        except Exception as e:
            logger.error(f"Error in reasoning: {e}", exc_info=True)
            answer = "None"

        # 3. Verification and fallback
        fallback_enabled = bool(getattr(self.settings, "qa_enable_fallback", True))
        if fallback_enabled:
            stage_t0 = time.monotonic()
            answer_ok = await self.remote_llm.check_answer(query, answer)
            raw_elapsed_s = time.monotonic() - stage_t0
            timing["check_answer_s"] = raw_elapsed_s
            elapsed_s = round(raw_elapsed_s, 2)
            if trace_enabled:
                logger.info(
                    "qa stage finished "
                    f"(stage=check_answer, elapsed_s={elapsed_s}, answer_ok={answer_ok})",
                    extra={
                        "stage": "check_answer",
                        "elapsed_s": elapsed_s,
                        "answer_ok": answer_ok,
                    },
                )
        else:
            answer_ok = None
            timing["check_answer_s"] = 0.0
            trace.append({"step": "fallback", "status": "disabled"})
            if trace_enabled:
                logger.info(
                    "qa stage skipped (stage=check_answer, reason=fallback_disabled)",
                    extra={"stage": "check_answer", "skipped": True},
                )
        if fallback_enabled and not answer_ok:
            trace.append({"step": "fallback", "reason": "verification_failed"})
            # Text-only fallback uses the merged tree, so it also works in multi-doc mode.
            if not visual_reasoning:
                stage_t0 = time.monotonic()
                clean_tree_data = tree.get_clean_structure()
                answer = await self.remote_llm.reason_whole(
                    query=query, data=str(clean_tree_data), image=None
                )
                raw_elapsed_s = time.monotonic() - stage_t0
                timing["reason_whole_s"] = raw_elapsed_s
                elapsed_s = round(raw_elapsed_s, 2)
                if trace_enabled:
                    logger.info(
                        "qa stage finished "
                        f"(stage=reason_whole_text_only, elapsed_s={elapsed_s}, "
                        f"answer_chars={len(answer or '')})",
                        extra={
                            "stage": "reason_whole_text_only",
                            "elapsed_s": elapsed_s,
                            "answer_chars": len(answer or ""),
                        },
                    )
            elif not isinstance(source_path, str):
                logger.warning(
                    "Multi-doc mode does not support visual whole-page fallback yet"
                )
            else:
                stage_t0 = time.monotonic()
                whole_doc = self.cropper.pdf_to_base64(source_path)
                clean_tree_data = tree.get_clean_structure()
                answer = await self.remote_llm.reason_whole(
                    query=query, data=str(clean_tree_data), image=whole_doc
                )
                raw_elapsed_s = time.monotonic() - stage_t0
                timing["reason_whole_s"] = raw_elapsed_s
                elapsed_s = round(raw_elapsed_s, 2)
                if trace_enabled:
                    logger.info(
                        "qa stage finished "
                        f"(stage=reason_whole, elapsed_s={elapsed_s}, "
                        f"answer_chars={len(answer or '')})",
                        extra={
                            "stage": "reason_whole",
                            "elapsed_s": elapsed_s,
                            "answer_chars": len(answer or ""),
                        },
                    )
        elif fallback_enabled:
            trace.append({"step": "verification", "status": "passed"})
        else:
            trace.append({"step": "verification", "status": "skipped"})

        if used_semantic_vector_retrieval:
            add_retriever_map(semantic_result, "semantic")
            add_retriever_map(vector_result, "vector")
        else:
            add_retriever_map(result, "location")

        retrieved_docs = self._format_retrieved_docs(
            result, file_names=file_names, retriever_by_key=retriever_by_key
        )

        # Update the impact values of tree nodes
        all_impact_updates = {}
        for path in result.text_map.keys():
            updates = tree.update_impact(path)
            all_impact_updates.update(updates)

        total_elapsed_s = time.monotonic() - qa_t0
        timing["qa_total_s"] = total_elapsed_s
        if trace_enabled:
            logger.info(
                "qa service finished "
                f"(elapsed_s={round(total_elapsed_s, 2)}, "
                f"retrieved_docs={len(retrieved_docs)}, answer_chars={len(answer or '')})",
                extra={
                    "elapsed_s": round(total_elapsed_s, 2),
                    "retrieved_docs": len(retrieved_docs),
                    "answer_chars": len(answer or ""),
                },
            )

        return {
            "answer": answer,
            "retrieved_documents": retrieved_docs,
            "node_impacts": all_impact_updates,
            "retrieval_trace": trace,
            "timing": timing,
        }

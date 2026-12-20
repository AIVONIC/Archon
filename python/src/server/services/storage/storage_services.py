"""
Storage Services

This module contains all storage service classes that handle document and data storage operations.
These services extend the base storage functionality with specific implementations.
"""

from typing import Any

from ...config.logfire_config import get_logger, safe_span
from .base_storage_service import BaseStorageService
from .document_storage_service import SourceDeletedDuringIngest, add_documents_to_supabase

import os as _os

# Chunk size is a function of the EMBEDDING MODEL's context window, not a
# constant. Archon's default model (text-embedding-3-small) accepts 8191 tokens,
# so the historical 5000-char default was correct for it. A deployment that
# repoints embeddings at a smaller local model must shrink this or the tail of
# every chunk is silently truncated away and becomes unsearchable -- measured on
# this estate at 92% of chunks affected, ~49% of their text lost.
#
# 1200 chars is ~300 tokens, comfortably inside a 512-token local model with room
# for the "query: "/"passage: " prefix. Raise it via ARCHON_CHUNK_SIZE only after
# checking the model actually accepts it.
DEFAULT_CHUNK_SIZE = int(_os.environ.get("ARCHON_CHUNK_SIZE", "1200"))



logger = get_logger(__name__)


class DocumentStorageService(BaseStorageService):
    """Service for handling document uploads with progress reporting."""

    async def upload_document(
        self,
        file_content: str,
        filename: str,
        source_id: str,
        knowledge_type: str = "documentation",
        tags: list[str] | None = None,
        extract_code_examples: bool = True,
        progress_callback: Any | None = None,
        cancellation_check: Any | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        """
        Upload and process a document file with progress reporting.

        Args:
            file_content: Document content as text
            filename: Name of the file
            source_id: Source identifier
            knowledge_type: Type of knowledge
            tags: Optional list of tags
            extract_code_examples: Whether to extract code examples from the document
            progress_callback: Optional callback for progress
            cancellation_check: Optional function to check for cancellation

        Returns:
            Tuple of (success, result_dict)
        """
        logger.info(f"Document upload starting: {filename} as {knowledge_type} knowledge")

        with safe_span(
            "upload_document",
            filename=filename,
            source_id=source_id,
            content_length=len(file_content),
        ) as span:
            try:
                # Progress reporting helper
                async def report_progress(message: str, percentage: int, batch_info: dict = None):
                    if progress_callback:
                        await progress_callback(message, percentage, batch_info)

                await report_progress("Starting document processing...", 10)

                # Use base class chunking
                chunks = await self.smart_chunk_text_async(
                    file_content,
                    chunk_size=DEFAULT_CHUNK_SIZE,
                    progress_callback=lambda msg, pct: report_progress(
                        f"Chunking: {msg}", 10 + float(pct) * 0.2
                    ),
                )

                if not chunks:
                    raise ValueError(f"No content could be extracted from {filename}. The file may be empty, corrupted, or in an unsupported format.")

                await report_progress("Preparing document chunks...", 30)

                # Prepare data for storage
                doc_url = f"file://{filename}"
                urls = []
                chunk_numbers = []
                contents = []
                metadatas = []
                total_word_count = 0

                # Process chunks with metadata
                for i, chunk in enumerate(chunks):
                    # Use base class metadata extraction
                    meta = self.extract_metadata(
                        chunk,
                        {
                            "chunk_index": i,
                            "url": doc_url,
                            "source": source_id,
                            "source_id": source_id,
                            "knowledge_type": knowledge_type,
                            "source_type": "file",  # FIX: Mark as file upload
                            "filename": filename,
                        },
                    )

                    if tags:
                        meta["tags"] = tags

                    urls.append(doc_url)
                    chunk_numbers.append(i)
                    contents.append(chunk)
                    metadatas.append(meta)
                    total_word_count += meta.get("word_count", 0)

                await report_progress("Updating source information...", 50)

                # Create URL to full document mapping
                url_to_full_document = {doc_url: file_content}

                # Update source information
                from ..source_management_service import extract_source_summary, update_source_info

                source_summary = await extract_source_summary(source_id, file_content[:5000])

                logger.info(f"Updating source info for {source_id} with knowledge_type={knowledge_type}")
                await update_source_info(
                    self.backend,
                    source_id,
                    source_summary,
                    total_word_count,
                    content=file_content[:1000],  # content for title generation
                    knowledge_type=knowledge_type,
                    tags=tags,
                    source_url=f"file://{filename}",
                    source_display_name=filename,
                    source_type="file",  # Mark as file upload
                )

                await report_progress("Storing document chunks...", 70)

                # Store documents. Keep what it RETURNS: the count of chunks actually stored.
                # This used to be discarded and len(chunks) reported instead, so an upload whose
                # inserts all failed still logged "completed successfully, chunks_stored=390".
                storage_stats = await add_documents_to_supabase(
                    backend=self.backend,
                    urls=urls,
                    chunk_numbers=chunk_numbers,
                    contents=contents,
                    metadatas=metadatas,
                    url_to_full_document=url_to_full_document,
                    batch_size=15,
                    progress_callback=progress_callback,
                    enable_parallel_batches=True,
                    provider=None,  # Use configured provider
                    cancellation_check=cancellation_check,
                )

                # Extract code examples if requested
                code_examples_count = 0
                if extract_code_examples and len(chunks) > 0:
                    try:
                        await report_progress("Extracting code examples...", 85)
                        
                        logger.info(f"🔍 DEBUG: Starting code extraction for {filename} | extract_code_examples={extract_code_examples}")
                        
                        # Import code extraction service
                        from ..crawling.code_extraction_service import CodeExtractionService
                        
                        code_service = CodeExtractionService(self.backend)
                        
                        # Create crawl_results format expected by code extraction service
                        # markdown: cleaned plaintext (HTML->markdown for HTML files, raw content otherwise)
                        # html: empty string to prevent HTML extraction path confusion
                        # content_type: proper type to guide extraction method selection
                        crawl_results = [{
                            "url": doc_url,
                            "markdown": file_content,  # Cleaned plaintext/markdown content
                            "html": "",  # Empty to prevent HTML extraction path
                            "content_type": "application/pdf" if filename.lower().endswith('.pdf') else (
                                "text/markdown" if filename.lower().endswith(('.html', '.htm', '.md')) else "text/plain"
                            )
                        }]
                        
                        logger.info(f"🔍 DEBUG: Created crawl_results with url={doc_url}, content_length={len(file_content)}")
                        
                        # Create progress callback for code extraction
                        async def code_progress_callback(data: dict):
                            logger.info(f"🔍 DEBUG: Code extraction progress: {data}")
                            if progress_callback:
                                # Map code extraction progress (0-100) to our remaining range (85-95)
                                raw_progress = data.get("progress", data.get("percentage", 0))
                                mapped_progress = 85 + (raw_progress / 100.0) * 10  # 85% to 95%
                                message = data.get("log", "Extracting code examples...")
                                await progress_callback(message, int(mapped_progress))
                        
                        logger.info("🔍 DEBUG: About to call extract_and_store_code_examples...")
                        code_examples_count = await code_service.extract_and_store_code_examples(
                            crawl_results=crawl_results,
                            url_to_full_document=url_to_full_document,
                            source_id=source_id,
                            progress_callback=code_progress_callback,
                            cancellation_check=cancellation_check,
                        )
                        
                        logger.info(f"🔍 DEBUG: Code extraction completed: {code_examples_count} code examples found for {filename}")
                        
                    except Exception as e:
                        # Log error with full traceback but don't fail the entire upload
                        logger.error(f"Code extraction failed for {filename}: {e}", exc_info=True)
                        code_examples_count = 0
                
                chunks_stored = int((storage_stats or {}).get("chunks_stored", 0))
                if chunks_stored < len(chunks):
                    # Not a success: part of the document is not retrievable, and saying
                    # "completed" is how a half-stored document went unnoticed before.
                    logger.error(
                        f"Document upload INCOMPLETE: filename={filename}, source_id={source_id}, "
                        f"chunks_stored={chunks_stored} of {len(chunks)}"
                    )
                    span.set_attribute("success", False)
                    span.set_attribute("chunks_stored", chunks_stored)
                    # A half-stored document answers from half the text and, because each
                    # upload gets a fresh source_id, is never replaced by the retry. Drop
                    # this attempt so the user's retry starts clean.
                    try:
                        await self.backend.table("archon_sources").delete().eq(
                            "source_id", source_id
                        ).execute()
                        logger.error(f"Removed the incomplete upload {source_id} ({filename})")
                    except Exception as cleanup_error:  # noqa: BLE001 - never mask the real failure
                        logger.error(
                            f"Could not remove the incomplete upload {source_id}: {cleanup_error}"
                        )
                    return False, {
                        # Shown to the person who uploaded: no jargon, says what to do.
                        "error": (
                            f'Something went wrong while saving "{filename}". '
                            "Please upload the document again."
                        ),
                        "detail": f"Stored {chunks_stored} of {len(chunks)} chunks for {filename}",
                        "chunks_stored": chunks_stored,
                        "chunks_total": len(chunks),
                        "source_id": source_id,
                    }

                await report_progress("Document upload completed!", 100)

                result = {
                    "chunks_stored": chunks_stored,
                    "code_examples_stored": code_examples_count,
                    "total_word_count": total_word_count,
                    "source_id": source_id,
                    "filename": filename,
                }

                span.set_attribute("success", True)
                span.set_attribute("chunks_stored", chunks_stored)
                span.set_attribute("code_examples_stored", code_examples_count)
                span.set_attribute("total_word_count", total_word_count)

                logger.info(
                    f"Document upload completed successfully: filename={filename}, chunks_stored={chunks_stored}, code_examples_stored={code_examples_count}, total_word_count={total_word_count}"
                )

                return True, result

            except SourceDeletedDuringIngest as e:
                # Superseded or removed while ingesting: an expected outcome of a document being
                # replaced, not a storage fault, so it is a warning and not an error storm.
                span.set_attribute("success", False)
                span.set_attribute("abandoned", True)
                logger.warning(f"Document upload abandoned, its source was deleted mid-ingest: {filename}: {e}")
                return False, {"error": f"Upload abandoned: {e}", "abandoned": True, "source_id": source_id}

            except Exception as e:
                span.set_attribute("success", False)
                span.set_attribute("error", str(e))
                logger.error(f"Error uploading document: {e}")

                # Error will be handled by caller

                return False, {"error": f"Error uploading document: {str(e)}"}

    async def store_documents(self, documents: list[dict[str, Any]], **kwargs) -> dict[str, Any]:
        """
        Store multiple documents. Implementation of abstract method.

        Args:
            documents: List of documents to store
            **kwargs: Additional options (progress_callback, etc.)

        Returns:
            Storage result
        """
        results = []
        for doc in documents:
            success, result = await self.upload_document(
                file_content=doc["content"],
                filename=doc["filename"],
                source_id=doc.get("source_id", "upload"),
                knowledge_type=doc.get("knowledge_type", "documentation"),
                tags=doc.get("tags"),
                extract_code_examples=doc.get("extract_code_examples", True),
                progress_callback=kwargs.get("progress_callback"),
                cancellation_check=kwargs.get("cancellation_check"),
            )
            results.append(result)

        return {
            "success": all(r.get("chunks_stored", 0) > 0 for r in results),
            "documents_processed": len(documents),
            "results": results,
        }

    async def process_document(self, document: dict[str, Any], **kwargs) -> dict[str, Any]:
        """
        Process a single document. Implementation of abstract method.

        Args:
            document: Document to process
            **kwargs: Additional processing options

        Returns:
            Processed document with metadata
        """
        # Extract text content
        content = document.get("content", "")

        # Chunk the content
        chunks = await self.smart_chunk_text_async(content)

        # Extract metadata for each chunk
        processed_chunks = []
        for i, chunk in enumerate(chunks):
            meta = self.extract_metadata(
                chunk, {"chunk_index": i, "source": document.get("source", "unknown")}
            )
            processed_chunks.append({"content": chunk, "metadata": meta})

        return {
            "chunks": processed_chunks,
            "total_chunks": len(chunks),
            "source": document.get("source"),
        }

    def store_code_examples(
        self, code_examples: list[dict[str, Any]]
    ) -> tuple[bool, dict[str, Any]]:
        """
        Store code examples. This is kept for backward compatibility.
        The actual implementation should use add_code_examples_to_supabase directly.

        Args:
            code_examples: List of code examples

        Returns:
            Tuple of (success, result)
        """
        try:
            if not code_examples:
                return True, {"code_examples_stored": 0}

            # This method exists for backward compatibility
            # The actual storage should be done through the proper service functions
            logger.warning(
                "store_code_examples is deprecated. Use add_code_examples_to_supabase directly."
            )

            return True, {"code_examples_stored": len(code_examples)}

        except Exception as e:
            logger.error(f"Error in store_code_examples: {e}")
            return False, {"error": str(e)}

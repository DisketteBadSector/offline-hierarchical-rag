# گزارش فاز ۵: نسخه‌بندی، چرخه عمر قطعه دانش و تشخیص تکرار و هم‌پوشانی

**نسخه سند:** `1.0.0-phase5`  
**تاریخ به‌روزرسانی:** `2026-11-15`  
**وضعیت:** تکمیل‌شده و پوشش‌داده‌شده با آزمون‌های واحد (`100% Passing`)

---

## ۱. کنترل نسخه دانش و چرخه عمر قطعه دانش (بخش‌های ۷.۲، ۷.۴ و ۷.۶ پروپوزال)

در فایل [`src/offline_rag/domain/knowledge/entities.py`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/domain/knowledge/entities.py):

1. **مدیریت نسخه‌های تغییرناپذیر (`KnowledgeItem` و `KnowledgeVersion`):**
   - هر قلم دانش (`KnowledgeItem`) با نسخه اولیه (`v1`) ایجاد می‌شود و با فراخوانی `add_version(...)` نسخه فعال جدید (`v2`، `v3` و ...) ثبت می‌گردد، در حالی که تمام نسخه‌های پیشین با حفظ کامل قطعات (`chunks`)، هش محتوا (`content_hash`)، فراداده لحظه‌ای (`metadata_snapshot`) و علت تغییر (`change_reason`) به حالت غیرفعال (`is_active=False`) در تاریخچه ممیزی باقی می‌مانند.
   - پشتیبانی از به‌روزرسانی فراداده در نسخه جدید (`updated_metadata`) با حفظ ناوردایی `initial_version_tag` و بررسی تطابق `owner_node_id`.
2. **چرخه عمر قطعه دانش (`KnowledgeChunk`) و نمایه‌سازی نسخه فعال:**
   - هر `KnowledgeChunk` دارای پراپرتی‌های `normalized_text`، `content_hash` (مبتنی بر SHA-256 متن نرمال‌شده) و متد `with_version(version_tag, inherited_metadata, text)` برای بازتولید قطعه در نسخه جدید است.
   - در [`KnowledgeApplicationService.update_knowledge_item`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/application/services/__init__.py#L88-L115)، پس از ثبت نسخه جدید، قطعات نسخه قبلی از `VectorIndexPort` حذف شده و صرفاً قطعات نسخه فعال (`active_chunks`) به‌صورت دسته‌ای (`embed_batch`) نمایه‌سازی می‌شوند.

---

## ۲. بهینه‌سازی مرزبندی و هم‌پوشانی خردسازی (`KnowledgeChunker`)

در فایل [`src/offline_rag/domain/knowledge/chunking.py`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/domain/knowledge/chunking.py):

- بودجه طول هر قطعه (`piece_budget`) هنگام فعال بودن `chunk_overlap_chars > 0` به‌گونه‌ای محاسبه می‌شود که فضای کافی برای افزودن کلمات هم‌پوشان انتهای قطعه قبلی (`_compute_word_safe_overlap`) باقی بماند و طول نهایی قطعه (`final_text`) هرگز از `max_chunk_chars` تجاوز نکند.
- آفست‌های مرزی زمینه (`context_boundary_start` و `context_boundary_end`) به‌صورت اکیداً صعودی و بدون شکستن کلمات فارسی یا انگلیسی در میانه کلمه ثبت می‌شوند.

---

## ۳. تشخیص تکرار دقیق، تکرار نزدیک، هم‌پوشانی و تفاوت فراداده (بخش ۷.۷ پروپوزال)

در فایل‌های [`src/offline_rag/domain/knowledge/deduplication.py`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/domain/knowledge/deduplication.py) و [`src/offline_rag/application/services/knowledge_deduplication_service.py`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/application/services/knowledge_deduplication_service.py):

| سطح تشخیص | مکانیزم پیاده‌سازی | خروجی در `DuplicateDetectionResult` |
| --- | --- | --- |
| **تکرار دقیق (`EXACT`)** | تطبیق `content_hash` فایل و همچنین تطبیق متن کامل نرمال‌شده فارسی (`normalize_persian_text` برای یکسان‌سازی `ي`/`ی`، `ك`/`ک` و نیم‌فاصله) در سطح گره | `is_exact_duplicate=True`، `exact_matches` و `exact_match_details` |
| **تکرار نزدیک (`NEAR`)** | محاسبه دسته‌ای Embedding (`embed_batch`) و شباهت کسینوسی قطعات `>= near_duplicate_threshold` | `near_duplicate_matches` (تجمیع تمام `matched_chunk_ids` به ازای هر سند) |
| **هم‌پوشانی بخشی (`OVERLAP`)** | شباهت کسینوسی قطعات در بازه `[overlap_threshold, near_duplicate_threshold)` بدون تکرار اسناد ثبت‌شده در `NEAR` | `overlap_matches` |
| **تفاوت فراداده در اقلام تکراری** | مقایسه فیلدهای توصیفی فراداده از طریق `MetadataRecord.diff_fields` | `metadata_divergent=True`، `differing_metadata_fields` و `has_metadata_divergence` |

---

## ۴. به‌روزرسانی‌های پایداری و بهینه‌سازی (`SQLite + FTS5` و آماده‌سازی فاز ۷/۸)

- **پایداری ACID روی دیسک (`SqliteUnitOfWork`, `SqliteVectorIndex`, `LocalFilesystemDocumentStorage`):** افزودن پیاده‌سازی استاندارد `sqlite3` (حالت `WAL` + `FTS5` + بردارهای `float32` BLOB) و ذخیره‌ساز فایل محلی با محافظت در برابر Path Traversal و محاسبه SHA-256.
- **بازاستفاده از بردارهای کش‌شده (`VectorIndexPort.get_item_vectors`):** در [`KnowledgeDeduplicationService`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/application/services/knowledge_deduplication_service.py)، بردار قطعات موجود از `VectorIndexPort` خوانده می‌شوند تا فقط قطعات کاندید جدید Embedding شوند.
- **به‌روزرسانی اتمیک بردارها و دانش مشتق‌شده:** در [`KnowledgeApplicationService._index_active_chunks`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/application/services/__init__.py) محاسبه بردار پیش از پاک‌کردن نسخه قبلی انجام می‌شود؛ همچنین متد [`KnowledgeItem.from_generated_answer`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/domain/knowledge/entities.py#L646-L703) برای ثبت پاسخ‌های تاییدشده به‌عنوان دانش `v1` اضافه شد.

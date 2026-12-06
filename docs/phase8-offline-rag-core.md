# گزارش فاز ۸: هسته بازیابی ترکیبی RAG آفلاین، فایروال استناد و پرسش‌وپاسخ محدود به گره

**نسخه سند:** `1.0.0-phase8`  
**تاریخ به‌روزرسانی:** `2026-11-29`  
**وضعیت:** تکمیل‌شده و پوشش‌داده‌شده با آزمون‌های واحد (`100% Passing`)

---

## ۱. بازیابی ترکیبی RRF، بسته‌بندی ساختاریافته زمینه و فایروال استناد (بخش‌های ۸.۱ و ۸.۴)

در فایل [`src/offline_rag/domain/rag/__init__.py`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/domain/rag/__init__.py):

1. **`HybridRanker` (ادغام خالص Reciprocal Rank Fusion):**
   - ادغام رتبه‌های بازیابی برداری (`VectorIndexPort.search`) و بازیابی واژگانی (`VectorIndexPort.lexical_search` مبتنی بر `FTS5 unicode61`) با فرمول `1 / (60 + rank)` بدون تکرار منطق BM25 در لایه دامنه.
2. **`StructureAwareContextPacker` (`max_context_chars = 4800`):**
   - متناسب‌سازی طول زمینه با سقف پنجره `4096` توکنی مدل `diba-base` روی سخت‌افزار مرجع `6GB VRAM`، حذف قطعات تکراری هم‌سند و درج هدر استنادی (`[citation | heading_path | p.N]`).
3. **`CitationFirewall` (دیوار آتش ضدتوهم استناد):**
   - تطبیق تک‌تک شناسه‌های `source_references` خروجی LLM با لیست سفید `RAGContextPackage.source_references`، حذف استنادهای ساختگی و اجبار `uncertainty_declared=True` در صورت نبود استناد معتبر.

---

## ۲. گارد آفلاین Loopback، چرخه ترتیبی VRAM و مدار قطع عدم قطعیت

1. **آداپتورهای اجرای محلی** در [`src/offline_rag/infrastructure/models/local_openai_adapter.py`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/infrastructure/models/local_openai_adapter.py):
   - `LocalhostOpenAICompatLLMAdapter` و `LocalhostOpenAICompatEmbeddingAdapter` در لحظه ساخت، میزبان URL را بررسی کرده و هر آدرسی به‌جز `{"localhost", "127.0.0.1", "::1"}` را با `DomainValidationError` مسدود می‌کنند (تضمین قید آفلاین بخش ۲۰).
   - `LocalModelRuntimeAdapter` بارگذاری ترتیبی تک‌مدل روی `6GB VRAM` و حالت هم‌زیستی اختیاری مدل Embedding روی CPU را مدیریت می‌کند.
2. **`RAGApplicationService`** در [`src/offline_rag/application/services/rag_application_service.py`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/application/services/rag_application_service.py):
   - پشتیبانی از دسترسی گره والد به فرزندان `KNOWLEDGE_SOURCE` لایه ۴ (مانند دسترسی `N-200` به `N-400`) و پاسخ‌گویی گره‌های لایه ۰ و ۱ بر روی خلاصه بسته‌های انتقال تاییدشده زیرمجموعه‌ها.
   - **مدار قطع عدم قطعیت (`Abstention Circuit-Breaker`):** در صورت خالی بودن زمینه بازیابی‌شده، بدون بارگذاری یا فراخوانی `diba-base` پاسخ مستند به کمبود دانش برمی‌گرداند و رکورد ممیزی را در جدول `rag_runs` ثبت می‌کند.
   - امکان ارتقای پاسخ معتبر به قلم دانش مشتق‌شده خردسازی‌شده از طریق `promote_response_to_knowledge`.


---

## ۳. سخت‌سازی فاز ۸ و یکپارچه‌سازی اسکیمای ۱۶ فازی (`MIGRATION_002`)

1. **یکپارچه‌سازی SQLite (`MIGRATION_002`)** در [`schema.py`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/infrastructure/persistence/sqlite/schema.py) و [`migrations.py`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/infrastructure/persistence/sqlite/migrations.py):
   - افزودن تریگر `trg_knowledge_chunks_ad` برای پاک‌سازی خودکار `knowledge_chunks_fts` پس از حذف قطعه دانش، فیلتر `cv.model_id` در `SqliteVectorIndex.search` برای جلوگیری از تداخل ابعاد مدل‌های مختلف Embedding، قید یکتایی یال `ux_ike_unique_edge` در `ike_relationships`، و تکمیل ستون‌های `executors`، `rag_runs` (`model_id`, `prompt_id`, `prompt_version`) و `proposals`.
2. **سخت‌سازی هسته RAG و اتصال مدل محلی:**
   - محدودسازی (`clamp`) سقف محرمانگی `RetrievalQuery` به `node.confidentiality` گره درخواست‌کننده در `RAGApplicationService.answer_query`.
   - یکسان‌سازی حذف علائم نگارشی فارسی در `_tokenize_persian_query` و `lexical_search`، و افزودن فلگ `--live-local` به [`scripts/run_phase8_rag.py`](file:///d:/git2/offlline-hierarchical-rag/scripts/run_phase8_rag.py) برای اتصال مستقیم به مدل‌های محلی تعریف‌شده در `models.yaml`.

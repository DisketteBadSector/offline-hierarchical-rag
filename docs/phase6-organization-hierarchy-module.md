# گزارش فاز ۶: ماژول گره، لایه و سلسله‌مراتب سازمانی و فلسفه معماری فازهای ۱ تا ۶

**نسخه سند:** `1.0.0-phase6`  
**تاریخ به‌روزرسانی:** `2026-11-15`  
**وضعیت:** تکمیل‌شده تا پایان فاز ۶ (`100% Passing`)

---

## ۱. پیاده‌سازی ماژول سلسله‌مراتب سازمانی (فاز ۶ — بخش‌های ۶، ۱۰.۱، ۱۸.۱ و ۱۹.۱)

در فایل‌های [`src/offline_rag/domain/organization/entities.py`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/domain/organization/entities.py) و [`src/offline_rag/application/services/__init__.py`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/application/services/__init__.py) تمام نیازمندی‌های فاز ۶ پیاده‌سازی شده‌اند:

1. **تعریف و به‌روزرسانی گره (`Node` Aggregate Root):**
   - نگهداری `node_id`، `name`، `layer_index`، `parent_node_id`، `activity_domain`، `boundary_type`، `confidentiality`، `transfer` و `attributes` همراه با متدهای تغییر وضعیت کنترل‌شده [`update_definition`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/domain/organization/entities.py#L367-L421) و [`mark_as_leaf`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/domain/organization/entities.py#L423-L430) و انتشار رویدادهای دامنه `NodeRegisteredEvent` و `NodeUpdatedEvent`.
2. **مدیریت مرز گره نهایی (`BoundaryType.LEAF` و `KNOWLEDGE_SOURCE`):**
   - پراپرتی [`tracks_internal_substructure`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/domain/organization/entities.py#L353-L356) مشخص می‌کند که گره‌های `LEAF` و `KNOWLEDGE_SOURCE` زیرساختار داخلی را خارج از مرز مدل‌سازی قرار می‌دهند (`tracks_internal_substructure=False` و `can_have_children=False`).
   - سرویس کاربردی [`HierarchyApplicationService.mark_node_as_leaf`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/application/services/__init__.py#L126-L128) پیش از تبدیل گره به `LEAF`، نبود فرزند فعال را کنترل کرده و قاعده `R-04` را تضمین می‌کند.
3. **مسیر سلسله‌مراتبی (`NodePath`) و روابط والد و فرزند:**
   - شیء مقداری تغییرناپذیر [`NodePath`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/domain/organization/entities.py#L36-L70) و متد [`OrganizationHierarchyValidator.resolve_node_path`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/domain/organization/entities.py#L533-L567) زنجیره کامل نیاکان از ریشه (`N-000`) تا هر گره را بدون حلقه (Cycle) محاسبه می‌کنند.
   - متد [`HierarchyApplicationService.list_subtree_nodes`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/application/services/__init__.py#L136-L148) تمام زیرمجموعه‌های مستقیم و غیرمستقیم یک گره را به ترتیب لایه بازمی‌گرداند.
4. **نیازمندی‌های انتقال ویژه هر لایه و گره (`LayerTransferRule` و `NodeTransferConfig`):**
   - پشتیبانی از `required_fields`، `extra_required_fields`، `required_topics`، `excluded_topics`، `detail_level`، `max_length` و `min_judge_score`.
   - متد [`Node.resolve_effective_transfer_rule`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/domain/organization/entities.py#L446-L466) قاعده پایه لایه هدف (`LayerIndex - 1`) را با فیلدهای الزامی اضافی و موضوعات مستثنای گره ادغام کرده و قاعده نهایی انتقال به بالا را تولید می‌کند.
5. **دسترسی به گره‌های منبع دانش لایه ۴ (`KNOWLEDGE_SOURCE`) در بازیابی:**
   - متد [`HierarchyApplicationService.resolve_readable_knowledge_node_ids`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/application/services/__init__.py#L156-L167) علاوه بر خود گره، فرزندان مستقیم از نوع `KNOWLEDGE_SOURCE` را در صورت رعایت سقف محرمانگی گره والد در اختیار [`RAGContextPackage`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/domain/rag/__init__.py#L31-L59) و `VectorIndexPort.search` قرار می‌دهد.

---

## ۲. چرا این معماری از میان معماری‌های موجود انتخاب شد؟ (مقایسه معماری)

برای پیاده‌سازی هسته RAG سلسله‌مراتبی آفلاین، چهار گزینه معماری رایج بررسی شد:

| معماری نامزد | نقطه قوت | علت رد یا انتخاب در این پروژه |
| --- | --- | --- |
| **۱. اسکریپتی / خط لوله خطی (Procedural RAG Pipeline)** | سرعت بالای نمونه‌سازی اولیه | **رد شد:** در برابر قواعد پیچیده سازمانی (`R-01..R-08`)، نسخه‌بندی تغییرناپذیر دانش، مرز محرمانگی گره‌ها و داوری چرخه‌ای به کد درهم‌تنیده (Spaghetti) تبدیل می‌شود و بدون اجرای واقعی مدل قابل تست واحد نیست. |
| **۲. معماری لایه‌ای سنتی دیتابیس‌محور (CRUD / Anemic Model)** | سادگی نگاشت جداول | **رد شد:** منطق کسب‌وکار در سرویس‌ها پراکنده می‌شود و موجودیت‌ها به کیسه‌های داده بدون ناوردایی تبدیل می‌شوند (امکان ثبت گره بدون والد، شکستن مرز `LEAF` یا حذف تاریخچه نسخه‌های دانش). |
| **۳. میکروسرویس توزیع‌شده (Distributed Microservices)** | مقیاس‌پذیری افقی ابری | **رد شد:** خارج از دامنه پروژه است؛ هدف پروژه یک هسته نرم‌افزاری آفلاین روی سخت‌افزار محدود (`6GB VRAM`) و بدون سربار شبکه و زیرساخت وب است. |
| **۴. طراحی دامنه‌محور غنی + معماری شش‌ضلعی (DDD + Hexagonal / Ports & Adapters)** | جداسازی کامل منطق دامنه از زیرساخت و مدل‌های هوش مصنوعی | **انتخاب شد (Best Practice):** هسته دامنه (`domain/`) ۱۰۰٪ خالص، قطعی (Deterministic) و بدون وابستگی به GPU، شبکه یا فریم‌ورک خارجی است؛ ابزارهای سنگین مانند `Docling`، مدل‌های Embedding/LLM/LVM و ذخیره‌سازی پشت پورت‌های لایه کاربردی (`application/ports/`) قرار دارند و با Test Double در کسری از ثانیه تست واحد می‌شوند. |

---

## ۳. فلسفه و دلیل وجودی هر یک از ۶ فاز پیاده‌سازی‌شده

1. **فاز ۱ (کشف دامنه، واژه‌نامه مشترک و فیکسچرهای پایه):**
   - **چرا؟** پیش از نوشتن کد، باید زبان مشترک (Ubiquitous Language) و قواعد تغییرناپذیر کسب‌وکار (`R-01` تا `R-08` در `nodes.yaml` و `layers.yaml`) تثبیت شوند تا مرزهای محرمانگی و گزارش‌دهی بین لایه‌های ۰ تا ۴ ابهامی نداشته باشند.
2. **فاز ۲ (خط پایه مدل‌های کوچک آفلاین و جداسازی پرامپت‌ها):**
   - **چرا؟** در محیط آفلاین با محدودیت `6GB VRAM`، بارگذاری هم‌زمان مدل‌های Embedding، LLM و LVM ممکن نیست (`ADR-P02-005`: بارگذاری ترتیبی). همچنین جداسازی کامل ۱۲ دسته پرامپت در فایل‌های مستقل `data/prompts/*.yaml` مانع از هاردکد شدن پرامپت‌ها در کد پایتون شده و نسخه‌بندی مستقل پرامپت‌ها را ممکن می‌سازد.
3. **فاز ۳ (معماری DDD و مدل دامنه اصلی در ۱۰ کانتکست مرزبندی‌شده):**
   - **چرا؟** تفکیک سامانه به ۱۰ Bounded Context (`organization`، `knowledge`، `rag`، `issue`، `executor`، `ike_model`، `transfer`، `evaluation`، `rfp`، `model_prompt`) و ۱۱ شیء مقداری تغییرناپذیر (`Value Object`) تضمین می‌کند که هیچ داده نامعتبری حتی در حافظه ساخته نشود (Self-Validating Domain Model).
4. **فاز ۴ (زیربنای ورود سند با Docling، فراداده و ارجاع دقیق به منبع):**
   - **چرا؟** پاسخ‌های RAG و بسته‌های انتقال بدون ارجاع دقیق (`SourceReference` شامل سند، نسخه، صفحه و مسیر سرفصل `heading_path`) قابل ممیزی نیستند. استفاده از آداپتور آفلاین `Docling` همراه با هوک `LvmLayoutAssistantPort` استخراج ساختاریافته جداول و سرفصل‌های اسناد `DOC`، `DOCX` و `PDF` را بدون اتصال به اینترنت فراهم می‌کند.
5. **فاز ۵ (نسخه‌بندی تغییرناپذیر، خردسازی هوشمند و تشخیص تکرار/هم‌پوشانی دانش):**
   - **چرا؟** در سازمان واقعی اسناد مدام ویرایش می‌شوند؛ حذف نسخه قبلی باعث از دست رفتن ردپای ممیزی (Audit Trail) پاسخ‌های قبلی می‌شود. در عین حال نمایه برداری فقط باید نسخه فعال (`active_version`) را بازیابی کند و ورود اسناد تکراری یا هم‌پوشان (حتی با حروف عربی/فارسی متفاوت یا فراداده متفاوت) پیش از آلوده‌سازی نمایه برداری شناسایی شود.
6. **فاز ۶ (ماژول گره، لایه، مرز گره برگ و قواعد انتقال اختصاصی هر لایه):**
   - **چرا؟** هسته RAG سلسله‌مراتبی باید بداند هر گره در کدام لایه قرار دارد، زنجیره نیاکان (`NodePath`) آن چیست، آیا زیرساختار داخلی آن باید مدل شود یا یک گره نهایی (`LEAF`) است، و هنگام انتقال دانش به لایه بالاتر دقیقاً چه فیلدها و موضوعاتی باید خلاصه‌سازی یا حذف شوند.

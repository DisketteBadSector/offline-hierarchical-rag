# گزارش فاز ۷: مدل‌سازی مسئله، زیرمسئله، گراف وابستگی و ماشین وضعیت محافظت‌شده

**نسخه سند:** `1.0.0-phase7`  
**وضعیت:** تکمیل‌شده و پوشش‌داده‌شده با آزمون‌های واحد (`100% Passing`)

## ۱. مؤلفه‌های پیاده‌سازی‌شده

1. **ماشین وضعیت محافظت‌شده و گراف بدون حلقه (DAG) در [`src/offline_rag/domain/issue/entities.py`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/domain/issue/entities.py):**
   - تعریف جدول انتقال مجاز `ALLOWED_ISSUE_TRANSITIONS` و متدهای `transition_to(...)` و `reopen(...)` با حفظ سازگاری مسیر `NEW -> SOLUTION_PROPOSED`، مسدودسازی `RESOLVED` هنگام باز بودن زیرمسئله‌ها، و الزام بازگشایی صریح برای خروج از `ARCHIVED`.
   - پیاده‌سازی مرتب‌سازی توپولوژیک Kahn در `validate_sub_issue_dag()` برای رد چرخه‌ها (`Cycle`) و وابستگی‌های معلق، همراه با `execution_waves()`.
   - غنی‌سازی سازگار با عقب `SubIssue` با `metadata`، `linked_knowledge_ids`، `candidate_executor_ids` و `proposed_solution`.
2. **تطبیق‌دهنده هیبرید مسائل در [`src/offline_rag/domain/issue/matching.py`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/domain/issue/matching.py):**
   - `IssueSimilarityMatcher` با ترکیب شباهت توکنی فارسی (`compute_persian_token_similarity`) و شباهت برداری NumPy برای دسته‌بندی `EXACT_DUPLICATE`، `OVERLAPPING` و `RELATED` و پیشنهاد خودکار اولویت و دامنه.
3. **پرامپت نسخه `1.1.0` و سرویس کاربردی مقاوم در [`data/prompts/issue_decomposition.yaml`](file:///d:/git2/offlline-hierarchical-rag/data/prompts/issue_decomposition.yaml) و [`src/offline_rag/application/services/issue_application_service.py`](file:///d:/git2/offlline-hierarchical-rag/src/offline_rag/application/services/issue_application_service.py):**
   - ارتقای `PRM-ISSUE-DEC` به `1.1.0` (با حفظ تاریخچه `1.0.0` و `0.9.0`) همراه با پارسر مقاوم `parse_llm_json_object` (پشتیبانی از بلوک Markdown، آرایه رشته‌ای یا شیء، و Fallback قطعی).
4. **پایدارسازی رابطه‌ای و اسکریپت اجرایی:**
   - ذخیره رابطه‌ای `issues` و `sub_issues` (`ON DELETE CASCADE` و `UNIQUE(parent_issue_id, relative_order)`) در `SqliteUnitOfWork` و اجرای نمونه از طریق [`scripts/run_phase7_issues.py`](file:///d:/git2/offlline-hierarchical-rag/scripts/run_phase7_issues.py).

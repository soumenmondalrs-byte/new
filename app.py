from datetime import datetime
import os
import time
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

st.set_page_config(page_title="SmartLib PhD Research System", layout="wide")

# ==========================================
# ১. ফাইল কনফিগারেশন ও ডেটাসেট লোডার
# ==========================================
DOCS_FILE = "documents.csv"
MASTER_FILE = "phd_12_stage_master_data.csv"
SEARCH_LOG_FILE = "stage5_7_search_system_logs.csv"
RETENTION_FILE = "stage9_delayed_retention_data.csv"


@st.cache_data
def load_local_documents(filepath):
  """আপনার ২০টি PDF-এর documents.csv ফাইল লোড ও স্ট্যান্ডার্ডাইজ করে"""
  if not os.path.exists(filepath):
    return pd.DataFrame()

  df = pd.read_csv(filepath)
  col_map = {c.lower().strip(): c for c in df.columns}

  standardized = pd.DataFrame()
  standardized["Doc_ID"] = df[
      col_map.get("doc_id", col_map.get("id", df.columns[0]))
  ].astype(str)
  standardized["Title"] = df[
      col_map.get(
          "title", df.columns[1] if len(df.columns) > 1 else df.columns[0]
      )
  ].fillna("Untitled Document")
  standardized["Authors"] = (
      df[col_map["authors"]].fillna("Unknown")
      if "authors" in col_map
      else "Research Authors"
  )
  standardized["Abstract"] = (
      df[col_map["abstract"]].fillna("")
      if "abstract" in col_map
      else standardized["Title"]
  )

  # Complexity কলাম ম্যাপ করা (1/2/3 অথবা Beginner/Intermediate/Advanced)
  if "complexity" in col_map:
    raw_comp = df[col_map["complexity"]].astype(str).str.strip().str.lower()
    comp_dict = {
        "1": "Beginner",
        "beginner": "Beginner",
        "low": "Beginner",
        "2": "Intermediate",
        "intermediate": "Intermediate",
        "medium": "Intermediate",
        "3": "Advanced",
        "advanced": "Advanced",
        "high": "Advanced",
    }
    standardized["Complexity"] = raw_comp.map(comp_dict).fillna("Intermediate")
  else:
    standardized["Complexity"] = "Intermediate"

  # Simplified / Beginner Summary ম্যাপ করা
  sum_col = (
      col_map.get("beginner_summary")
      or col_map.get("simplified_summary")
      or col_map.get("summary")
  )
  if sum_col:
    standardized["Summary"] = df[sum_col].fillna(
        standardized["Abstract"].str[:250] + "..."
    )
  else:
    standardized["Summary"] = standardized["Abstract"].str[:250] + "..."

  standardized["Methodology"] = (
      df[col_map["methodology"]].fillna("Not specified")
      if "methodology" in col_map
      else ""
  )
  standardized["Key_Findings"] = (
      df[col_map["key_findings"]].fillna("Not specified")
      if "key_findings" in col_map
      else ""
  )

  standardized["Search_Corpus"] = (
      standardized["Title"].astype(str)
      + " "
      + standardized["Abstract"].astype(str)
      + " "
      + standardized["Summary"].astype(str)
  )
  return standardized


def append_to_csv(filename, data_dict):
  df = pd.DataFrame([data_dict])
  header = not os.path.exists(filename)
  df.to_csv(filename, mode="a", header=header, index=False, encoding="utf-8-sig")


# Session State ইনিশিয়ালাইজেশন
if "session_start" not in st.session_state:
  st.session_state.session_start = time.time()
if "queries_executed" not in st.session_state:
  st.session_state.queries_executed = []
if "clicked_docs" not in st.session_state:
  st.session_state.clicked_docs = []

# ==========================================
# ২. ডেটাসেট যাচাই ও হেডার
# ==========================================
docs_df = load_local_documents(DOCS_FILE)

st.title(
    "🎓 SmartLib: Personalized Information Retrieval & Assimilation Portal"
)

if docs_df.empty:
  st.error(
      f"⚠️ '{DOCS_FILE}' ফাইলটি খুঁজে পাওয়া যায়নি! অনুগ্রহ করে আপনার ২০টি PDF-এর"
      " `documents.csv` ফাইলটি `app.py`-এর ফোল্ডারে রাখুন।"
  )
  st.stop()
else:
  st.caption(
      f"📚 Connected Local Knowledge Base: **{len(docs_df)} Curated PDF"
      " Documents** loaded successfully."
  )

tab_main, tab_retention, tab_admin = st.tabs([
    "🔬 Main Experiment (Stages 1–8, 10–12)",
    "⏳ Delayed Retention Test (Stage 9)",
    "📊 Researcher Dashboard & CSV Export",
])

# ==============================================================================
# TAB 1: MAIN EXPERIMENT (Stages 1–8 & 10–12)
# ==============================================================================
with tab_main:
  col_left, col_right = st.columns([1.05, 1.45])

  with col_left:
    # ------------------------------------------
    # Stage 1: Questionnaire – Section A: User Background (7 Questions)
    # ------------------------------------------
    st.subheader("1️⃣ Questionnaire – Section A: User Background")
    user_id = st.text_input("Participant User ID (যেমন: U01)", value="U01")
    group = st.selectbox(
        "Assigned Experiment Group",
        ["Group A (Traditional IR)", "Group B (Personalized IR)"],
    )

    edu_level = st.selectbox(
        "1. Educational Qualification",
        ["UG", "PG", "Research Scholar", "Professional"],
    )
    subject = st.selectbox(
        "2. Subject Specialization",
        ["Science", "Arts", "Commerce", "Social Science"],
    )
    age_group = st.selectbox(
        "3. Age Group",
        ["18–25", "26–35", "36–45", "Above 45"],
    )
    internet_usage = st.radio(
        "4. Internet Usage",
        ["Daily", "Weekly", "Occasionally"],
        horizontal=True,
    )
    ir_exp = st.radio(
        "5. Search Engine Experience",
        ["Beginner", "Intermediate", "Advanced"],
        horizontal=True,
    )
    acad_db_usage = st.radio(
        "6. Academic Database Usage",
        ["Never", "Occasionally", "Frequently"],
        horizontal=True,
    )
    dig_lib_usage = st.radio(
        "7. Digital Library Usage",
        ["Yes", "No"],
        horizontal=True,
    )

    st.markdown("---")

    # ------------------------------------------
    # Stage 2: Knowledge Level (Pre-Test -> User Modelling)
    # ------------------------------------------
    st.subheader("2️⃣ Pre-Test Knowledge Level (User Modelling)")
    q1 = st.radio(
        "Q1. Information Retrieval (IR)-এর প্রধান কাজ কী?",
        [
            "Hardware Repair",
            "Information Search & Retrieval",
            "File Printing",
        ],
        index=1,
    )
    q2 = st.radio(
        "Q2. User Modelling কেন ব্যবহার করা হয়?",
        [
            "সবাইকে একই ফলাফল দেখাতে",
            "ব্যবহারকারীর জ্ঞান ও চাহিদা অনুযায়ী তথ্য সাজাতে",
            "ডেটা মুছে ফেলতে",
        ],
        index=1,
    )
    q3 = st.radio(
        "Q3. Information Assimilation বলতে কী বোঝায়?",
        [
            "শুধু ডকুমেন্ট ডাউনলোড",
            "তথ্য বোঝা, মনে রাখা ও বাস্তব ক্ষেত্রে প্রয়োগ করা",
            "সার্ভার বন্ধ করা",
        ],
        index=1,
    )

    k_score = sum([
        q1 == "Information Search & Retrieval",
        q2 == "ব্যবহারকারীর জ্ঞান ও চাহিদা অনুযায়ী তথ্য সাজাতে",
        q3 == "তথ্য বোঝা, মনে রাখা ও বাস্তব ক্ষেত্রে প্রয়োগ করা",
    ])
    knowledge_pct = round((k_score / 3) * 100, 1)

    if knowledge_pct < 40:
      user_model_level = "Beginner"
    elif knowledge_pct < 70:
      user_model_level = "Intermediate"
    else:
      user_model_level = "Advanced"

    st.info(
        f"🧠 Detected User Model: **{user_model_level}** ({knowledge_pct}%)"
    )

    # ------------------------------------------
    # Stage 3: Information Needs
    # ------------------------------------------
    st.subheader("3️⃣ Information Needs")
    info_need = st.selectbox(
        "Primary Search Purpose",
        ["Learning Need", "Research Need", "Professional Need"],
    )
    detail_level = st.selectbox(
        "Required Information Depth",
        ["Short Summary", "Moderate Explanation", "Full Research Details"],
    )

    # ------------------------------------------
    # Stage 4: User Preferences (Likert Scale)
    # ------------------------------------------
    st.subheader("4️⃣ User Preferences (Likert 1–5)")
    pref_simple = st.slider(
        "আমি সহজ ভাষায় লেখা সারসংক্ষেপ পছন্দ করি", 1, 5, 4
    )
    pref_summary = st.slider(
        "মূল Abstract-এর আগে Simplified Summary দেখতে চাই", 1, 5, 5
    )
    pref_visual = st.slider(
        "Key Findings ও Methodology আলাদাভাবে দেখলে বুঝতে সুবিধা হয়", 1, 5, 4
    )

  with col_right:
    # ------------------------------------------
    # Stage 5 & 7: TF-IDF Search Engine & Personalization
    # ------------------------------------------
    st.subheader("5️⃣ & 7️⃣ SmartLib Search Engine (20 PDF Knowledge Base)")
    query = st.text_input(
        "আপনার অনুসন্ধান বিষয় লিখুন (Search Query):",
        placeholder="যেমন: personalization, user model, library, retrieval...",
    )

    if st.button("🔍 Search Documents") and query:
      t0 = time.time()
      st.session_state.queries_executed.append(query)

      vectorizer = TfidfVectorizer(stop_words="english")
      tfidf_matrix = vectorizer.fit_transform(docs_df["Search_Corpus"])
      query_vec = vectorizer.transform([query])
      sim_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

      results_df = docs_df.copy()
      results_df["Base_Score"] = sim_scores

      if group == "Group B (Personalized IR)":
        level_boost = results_df["Complexity"].apply(
            lambda c: 0.35 if c == user_model_level else 0.0
        )
        results_df["Final_Score"] = results_df["Base_Score"] + level_boost
      else:
        results_df["Final_Score"] = results_df["Base_Score"]

      top_results = results_df.sort_values(
          by="Final_Score", ascending=False
      ).head(5)

      response_time_ms = round((time.time() - t0) * 1000, 2)
      relevant_hits = sum(top_results["Base_Score"] > 0.05)
      precision_at_5 = round(relevant_hits / 5, 2)

      append_to_csv(
          SEARCH_LOG_FILE,
          {
              "User_ID": user_id,
              "Group": group,
              "User_Model_Level": user_model_level,
              "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
              "Query": query,
              "System_Response_ms": response_time_ms,
              "Precision_at_5": precision_at_5,
              "Top_Doc_ID": top_results.iloc[0]["Doc_ID"],
              "Top_Doc_Title": top_results.iloc[0]["Title"],
          },
      )

      st.caption(
          f"⚙️ System Performance Log: Response = {response_time_ms} ms |"
          f" Precision@5 = {precision_at_5} | Mode = {group}"
      )

      for idx, row in top_results.iterrows():
        with st.expander(
            f"📄 [{row['Doc_ID']}] {row['Title']}  |  Level: {row['Complexity']}"
        ):
          st.write(f"**Authors:** {row['Authors']}")

          if group == "Group B (Personalized IR)":
            st.success(
                f"💡 **Personalized Simplified Summary ({user_model_level} Aid):**"
                f" {row['Summary']}"
            )
            if row["Key_Findings"]:
              st.info(f"🎯 **Key Findings:** {row['Key_Findings']}")
            if row["Methodology"] and user_model_level in [
                "Intermediate",
                "Advanced",
            ]:
              st.write(f"🔬 **Methodology:** {row['Methodology']}")
            with st.popover("📖 Read Full Original Abstract"):
              st.write(row["Abstract"])
          else:
            st.write(f"**Abstract:** {row['Abstract']}")

          if st.button(
              f"✅ Select & Read Document ({row['Doc_ID']})",
              key=f"sel_{row['Doc_ID']}_{len(st.session_state.queries_executed)}",
          ):
            st.session_state.clicked_docs.append(row["Doc_ID"])
            st.toast(f"Document {row['Doc_ID']} logged in Search Behaviour!")

    st.markdown("---")

    # Stage 6: Existing IR Features Checklist
    st.subheader("6️⃣ Existing IR Features Evaluation (Checklist)")
    c1, c2 = st.columns(2)
    with c1:
      f1 = st.checkbox("Keyword Search কার্যকর ছিল", value=True)
      f2 = st.checkbox("Relevance Ranking সঠিক ছিল", value=True)
    with c2:
      f3 = st.checkbox("Summary উপস্থাপনা সহজবোধ্য ছিল", value=True)
      f4 = st.checkbox("তথ্য খুঁজে পেতে কম সময় লেগেছে", value=True)
    ir_feature_score = sum([f1, f2, f3, f4])

    # Stage 8 & 10: Understanding & Application Tests
    st.subheader("8️⃣ & 🔟 Information Assimilation Evaluation")
    understanding_ans = st.text_area(
        "8️⃣ Understanding (Comprehension Test): পঠিত PDF ডকুমেন্টগুলোর মূল"
        " বক্তব্য নিজের ভাষায় লিখুন:"
    )
    understanding_score = st.slider(
        "Understanding Score (Evaluated 0–20)", 0, 20, 15
    )

    application_ans = st.text_area(
        "🔟 Application (Practical Test): বাস্তব গ্রন্থাগার পরিষেবায় এই"
        " জ্ঞান কীভাবে প্রয়োগ করবেন?"
    )
    application_score = st.slider(
        "Application Score (Evaluated 0–10)", 0, 10, 8
    )

    # Stage 11 & 12: Satisfaction & User Opinions
    st.subheader("1️⃣1️⃣ & 1️⃣2️⃣ User Experience & Interview Feedback")
    satisfaction_score = st.slider(
        "11. Overall Satisfaction (1 = Very Low, 5 = Very High)", 1, 5, 4
    )
    interview_opinion = st.text_area(
        "12. User Opinions (Qualitative Feedback): সিস্টেমটি ব্যবহারের"
        " অভিজ্ঞতা ও পরামর্শ লিখুন:"
    )

    # চূড়ান্ত সংরক্ষণ বাটন (Section A-এর সব ৭টি কলামসহ)
    if st.button(
        "✅ Submit & Save Complete Research Data (Stages 1–12)", type="primary"
    ):
      total_time_min = round(
          (time.time() - st.session_state.session_start) / 60, 2
      )
      master_record = {
          "User_ID": user_id,
          "Group": group,
          "1_Educational_Qualification": edu_level,
          "1_Subject_Specialization": subject,
          "1_Age_Group": age_group,
          "1_Internet_Usage": internet_usage,
          "1_Search_Engine_Experience": ir_exp,
          "1_Academic_Database_Usage": acad_db_usage,
          "1_Digital_Library_Usage": dig_lib_usage,
          "2_Pre_Knowledge_Pct": knowledge_pct,
          "2_User_Model_Level": user_model_level,
          "3_Information_Need": info_need,
          "3_Required_Depth": detail_level,
          "4_Pref_Simple": pref_simple,
          "4_Pref_Summary": pref_summary,
          "4_Pref_Visual": pref_visual,
          "5_Total_Queries": len(st.session_state.queries_executed),
          "5_Selected_Docs": ",".join(set(st.session_state.clicked_docs)),
          "5_Selected_Docs_Count": len(set(st.session_state.clicked_docs)),
          "5_Total_Time_Min": total_time_min,
          "6_IR_Features_Score": ir_feature_score,
          "8_Understanding_Text": understanding_ans,
          "8_Understanding_Score": understanding_score,
          "10_Application_Text": application_ans,
          "10_Application_Score": application_score,
          "11_Satisfaction_Score": satisfaction_score,
          "12_Interview_Opinion": interview_opinion,
      }
      append_to_csv(MASTER_FILE, master_record)
      st.success(
          f"🎉 {user_id}-এর সম্পূর্ণ ডেটা '{MASTER_FILE}' ফাইলে সংরক্ষিত হয়েছে!"
      )

# ==============================================================================
# TAB 2: STAGE 9 - DELAYED RETENTION TEST
# ==============================================================================
with tab_retention:
  st.subheader("9️⃣ Delayed Retention Test (৭ দিন পর পূরণীয়)")
  ret_user_id = st.text_input("Participant User ID (যেমন: U01)", value="U01")
  days_gap = st.number_input("মূল পরীক্ষার পর কত দিন অতিবাহিত হয়েছে?", 1, 30, 7)
  recall_ans = st.text_area(
      "গত সপ্তাহে পঠিত PDF ডকুমেন্টগুলোর প্রধান ফলাফল ও ধারণা স্মৃতি থেকে লিখুন:"
  )
  retention_score = st.slider("Retention Score (0–20)", 0, 20, 14)

  if st.button("💾 Save Retention Data"):
    append_to_csv(
        RETENTION_FILE,
        {
            "User_ID": ret_user_id,
            "Days_After_Test": days_gap,
            "Recall_Response": recall_ans,
            "9_Retention_Score": retention_score,
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    st.success(
        f"✅ {ret_user_id}-এর Retention ডেটা '{RETENTION_FILE}'-এ সংরক্ষিত হয়েছে!"
    )

# ==============================================================================
# TAB 3: RESEARCHER DASHBOARD & EXPORT
# ==============================================================================
with tab_admin:
  st.subheader("📥 Download Collected Research CSV Files")

  for label, fname in [
      ("Master Dataset (Stages 1–12)", MASTER_FILE),
      ("Search & System Logs (Stages 5 & 7)", SEARCH_LOG_FILE),
      ("Delayed Retention Data (Stage 9)", RETENTION_FILE),
  ]:
    if os.path.exists(fname):
      df_temp = pd.read_csv(fname)
      st.write(f"**{label}** — মোট রেকর্ড: {len(df_temp)}")
      st.download_button(
          label=f"⬇️ Download {fname}",
          data=df_temp.to_csv(index=False).encode("utf-8-sig"),
          file_name=fname,
          mime="text/csv",
      )

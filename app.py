from datetime import datetime
import os
import re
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
USER_PROFILE_FILE = "part3_user_profiles.csv"
SEARCH_LOG_FILE = "stage5_search_behaviour_log.csv"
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


# ==========================================
# PART 3: Rule-Based User Modelling Engine
# ==========================================
def determine_personalization_strategy(
    knowledge_level, need_cat_short, edu_level, preferred_info_type
):
  """ধাপ ৯: Rule-Based User Modelling Rules নির্ধারণ করে"""
  if edu_level == "Professional" or need_cat_short == "Professional Need":
    condition = "Professional + Application"
    strategy = "Case Studies and Guidelines"
    target_complexity = "Intermediate"
  elif knowledge_level == "Advanced" and need_cat_short == "Research Need":
    condition = "Advanced + Research"
    strategy = "Research Papers"
    target_complexity = "Advanced"
  elif knowledge_level == "Intermediate":
    condition = "Intermediate + Learning"
    strategy = "Explanatory Articles"
    target_complexity = "Intermediate"
  else:
    condition = "Beginner + Learning"
    strategy = "Introductory Content"
    target_complexity = "Beginner"

  # যদি ব্যবহারকারী Section B-তে নির্দিষ্ট Content Type পছন্দ করে থাকেন তাও যুক্ত হবে
  if preferred_info_type:
    strategy = f"{strategy} (Preferred: {preferred_info_type})"

  return condition, strategy, target_complexity


# Session State ইনিশিয়ালাইজেশন
if "session_start" not in st.session_state:
  st.session_state.session_start = time.time()
if "queries_executed" not in st.session_state:
  st.session_state.queries_executed = []
if "clicked_docs" not in st.session_state:
  st.session_state.clicked_docs = []
if "selected_doc" not in st.session_state:
  st.session_state.selected_doc = "None"
if "last_num_results" not in st.session_state:
  st.session_state.last_num_results = 0
if "last_search_results" not in st.session_state:
  st.session_state.last_search_results = pd.DataFrame()
if "last_perf_metrics" not in st.session_state:
  st.session_state.last_perf_metrics = {}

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
    "🔬 Main Experiment (Stages 1–12)",
    "⏳ Delayed Retention Test (Stage 9)",
    "📊 Researcher Dashboard & CSV Export",
])

# ==============================================================================
# TAB 1: MAIN EXPERIMENT
# ==============================================================================
with tab_main:
  col_left, col_right = st.columns([1.2, 1.3])

  with col_left:
    # ------------------------------------------
    # Stage 1: Questionnaire – Section A: User Background
    # ------------------------------------------
    st.subheader("1️⃣ Questionnaire – Section A: User Background")
    st.caption(
        "🔒 Privacy Notice: আসল নাম ব্যবহার করবেন না। কেবল U01, U02, U03-এর"
        " মতো Unique User ID ব্যবহার করুন।"
    )
    user_id = st.text_input(
        "Unique User ID (যেমন: U01, U02, U03)",
        placeholder="U01",
        key="main_user_id",
    )
    if user_id and not re.match(r"^U\d{2,3}$", user_id.strip().upper()):
      st.warning(
          "⚠️ অনুগ্রহ করে সঠিক ফরম্যাটে Unique User ID দিন (যেমন: U01, U02)।"
      )

    group = st.selectbox(
        "Assigned Experiment Group",
        ["Group A (Traditional IR)", "Group B (Personalized IR)"],
        index=None,
        placeholder="Select Group...",
        key="main_group",
    )

    edu_level = st.selectbox(
        "1. Educational Qualification",
        ["UG", "PG", "Research Scholar", "Professional"],
        index=None,
        placeholder="Select Educational Qualification...",
        key="sec_a_edu",
    )
    subject = st.selectbox(
        "2. Subject Specialization",
        ["Science", "Arts", "Commerce", "Social Science"],
        index=None,
        placeholder="Select Subject Specialization...",
        key="sec_a_sub",
    )
    age_group = st.selectbox(
        "3. Age Group",
        ["18–25", "26–35", "36–45", "Above 45"],
        index=None,
        placeholder="Select Age Group...",
        key="sec_a_age",
    )
    internet_usage = st.radio(
        "4. Internet Usage",
        ["Daily", "Weekly", "Occasionally"],
        index=None,
        horizontal=True,
        key="sec_a_net",
    )
    ir_exp = st.radio(
        "5. Search Engine Experience",
        ["Beginner", "Intermediate", "Advanced"],
        index=None,
        horizontal=True,
        key="sec_a_exp",
    )
    acad_db_usage = st.radio(
        "6. Academic Database Usage",
        ["Never", "Occasionally", "Frequently"],
        index=None,
        horizontal=True,
        key="sec_a_db",
    )
    dig_lib_usage = st.radio(
        "7. Digital Library Usage",
        ["Yes", "No"],
        index=None,
        horizontal=True,
        key="sec_a_lib",
    )

    st.markdown("---")

    # ------------------------------------------
    # Stage 2: User Knowledge Level Measurement (Method A + Method B)
    # ------------------------------------------
    st.subheader("2️⃣ User Knowledge Level Measurement")
    st.markdown(
        "**Method A: Self-Assessment Questionnaire (বিষয়: Artificial"
        " Intelligence in Library Services)**"
    )
    st.caption(
        "১–৫ স্কেলে মূল্যায়ন করুন: 1 = No Knowledge | 2 = Basic | 3 = Moderate"
        " | 4 = Good | 5 = Expert"
    )

    scale_options = [
        "1 - No Knowledge",
        "2 - Basic Knowledge",
        "3 - Moderate Knowledge",
        "4 - Good Knowledge",
        "5 - Expert Knowledge",
    ]

    sa_1 = st.radio(
        "1. আপনি Artificial Intelligence সম্পর্কে কতটা জানেন?",
        scale_options,
        index=None,
        key="sa_q1",
    )
    sa_2 = st.radio(
        "2. Library Services-এ AI-এর ব্যবহার সম্পর্কে আপনার ধারণা কী?",
        scale_options,
        index=None,
        key="sa_q2",
    )
    sa_3 = st.radio(
        "3. AI-based Information Retrieval System ব্যবহার করেছেন কি?",
        scale_options,
        index=None,
        key="sa_q3",
    )
    sa_4 = st.radio(
        "4. AI Recommendation System সম্পর্কে জানেন কি?",
        scale_options,
        index=None,
        key="sa_q4",
    )
    sa_5 = st.radio(
        "5. AI এবং Machine Learning-এর মধ্যে পার্থক্য বুঝতে পারেন কি?",
        scale_options,
        index=None,
        key="sa_q5",
    )

    sa_responses = [sa_1, sa_2, sa_3, sa_4, sa_5]
    if all(sa_responses):
      sa_scores = [int(r.split(" - ")[0]) for r in sa_responses]
      sa_mean = round(sum(sa_scores) / 5, 2)
      sa_pct = round((sum(sa_scores) / 25) * 100, 1)
    else:
      sa_scores = [0, 0, 0, 0, 0]
      sa_mean = 0.0
      sa_pct = 0.0

    st.markdown("**Method B: Objective Knowledge Test (প্রকৃত জ্ঞান পরিমাপ)**")
    q1 = st.radio(
        "Q1. Artificial Intelligence-এর প্রধান উদ্দেশ্য কী?",
        [
            "Data Storage",
            "Human-like Intelligent Tasks সম্পাদন",
            "Printing",
            "File Management",
        ],
        index=None,
        key="obj_q1",
    )
    q2 = st.radio(
        "Q2. Information Retrieval System-এর প্রধান কাজ কী?",
        [
            "Information Search and Retrieval",
            "Hardware Repair",
            "Operating System Installation",
            "Data Entry",
        ],
        index=None,
        key="obj_q2",
    )
    q3 = st.radio(
        "Q3. Personalization-এর মূল উদ্দেশ্য কী?",
        [
            "সব ব্যবহারকারীকে একই তথ্য দেওয়া",
            "ব্যবহারকারীর প্রয়োজন অনুযায়ী তথ্য প্রদান",
            "শুধু Document Storage",
            "Network Management",
        ],
        index=None,
        key="obj_q3",
    )

    obj_answers = [q1, q2, q3]
    if all(obj_answers):
      k_score = sum([
          q1 == "Human-like Intelligent Tasks সম্পাদন",
          q2 == "Information Search and Retrieval",
          q3 == "ব্যবহারকারীর প্রয়োজন অনুযায়ী তথ্য প্রদান",
      ])
      knowledge_pct = round((k_score / 3) * 100, 1)

      if knowledge_pct < 40:
        user_model_level = "Beginner"
      elif knowledge_pct < 70:
        user_model_level = "Intermediate"
      else:
        user_model_level = "Advanced"
    else:
      knowledge_pct = 0.0
      user_model_level = "Pending"

    st.markdown("---")

    # ------------------------------------------
    # Stage 3: Information Need Collection (Questionnaire – Section B)
    # ------------------------------------------
    st.subheader("3️⃣ Information Need Collection (Questionnaire – Section B)")

    need_category = st.selectbox(
        "Primary Information Need Category",
        [
            "Learning Need (নতুন বিষয় শেখা)",
            "Research Need (গভীর গবেষণার তথ্য)",
            "Professional Need (বাস্তব কাজে প্রয়োগ)",
        ],
        index=None,
        placeholder="Select Primary Need Category...",
        key="sec_b_cat",
    )

    need_q1_purpose = st.selectbox(
        "1. আপনি সাধারণত কী উদ্দেশ্যে তথ্য অনুসন্ধান করেন?",
        [
            "Academic Learning",
            "Research Work",
            "Competitive Examination",
            "Professional Development",
            "General Knowledge",
        ],
        index=None,
        placeholder="Select Search Purpose...",
        key="sec_b_q1",
    )

    need_q2_type = st.selectbox(
        "2. আপনি কোন ধরনের তথ্য বেশি খোঁজেন?",
        [
            "Basic Information",
            "Detailed Explanation",
            "Research Articles",
            "Case Studies",
            "Practical Guidelines",
        ],
        index=None,
        placeholder="Select Information Type...",
        key="sec_b_q2",
    )

    need_q3_depth = st.selectbox(
        "3. আপনি সাধারণত কতটা বিস্তারিত তথ্য চান?",
        [
            "Very Short",
            "Short Explanation",
            "Moderate Detail",
            "Detailed Information",
        ],
        index=None,
        placeholder="Select Information Depth...",
        key="sec_b_q3",
    )

    need_q4_problem = st.selectbox(
        "4. আপনার Information Search-এর প্রধান সমস্যা কী?",
        [
            "Relevant Information খুঁজে পাওয়া কঠিন।",
            "অতিরিক্ত Search Results।",
            "কঠিন ভাষা।",
            "Information বুঝতে অসুবিধা।",
            "Reliable Source নির্বাচন করতে অসুবিধা।",
        ],
        index=None,
        placeholder="Select Main Search Problem...",
        key="sec_b_q4",
    )

    st.markdown("---")

    # ------------------------------------------
    # Stage 4: User Preferences Collection
    # ------------------------------------------
    st.subheader("4️⃣ User Preferences Collection")
    st.markdown("**Part A: Information Presentation Parameters**")

    p_col1, p_col2 = st.columns(2)
    with p_col1:
      pref_doc_type = st.selectbox(
          "Document Type",
          ["PDF", "Article", "Book", "Video"],
          index=None,
          placeholder="Select Document Type...",
          key="pref_param_doctype",
      )
      pref_reading_style = st.selectbox(
          "Reading Style",
          ["Simple", "Technical"],
          index=None,
          placeholder="Select Reading Style...",
          key="pref_param_style",
      )
      pref_doc_length = st.selectbox(
          "Document Length",
          ["Short", "Medium", "Long"],
          index=None,
          placeholder="Select Document Length...",
          key="pref_param_length",
      )

    with p_col2:
      pref_language = st.selectbox(
          "Language",
          ["Bengali", "English", "Hindi"],
          index=None,
          placeholder="Select Language...",
          key="pref_param_lang",
      )
      pref_info_format = st.selectbox(
          "Information Format",
          ["Summary", "Full Text"],
          index=None,
          placeholder="Select Information Format...",
          key="pref_param_format",
      )
      pref_presentation = st.selectbox(
          "Presentation",
          ["Text", "Table", "Diagram"],
          index=None,
          placeholder="Select Presentation...",
          key="pref_param_pres",
      )

    st.markdown("**Part B: Questionnaire – Section C (5-Point Likert Scale)**")
    st.caption(
        "1 = Strongly Disagree | 2 = Disagree | 3 = Neutral | 4 = Agree | 5 ="
        " Strongly Agree"
    )

    likert_opts = [
        "1 - Strongly Disagree",
        "2 - Disagree",
        "3 - Neutral",
        "4 - Agree",
        "5 - Strongly Agree",
    ]

    sec_c_q1 = st.radio(
        "1. আমি সহজ ভাষায় লেখা Information পছন্দ করি।",
        likert_opts,
        index=None,
        horizontal=True,
        key="sec_c_q1",
    )
    sec_c_q2 = st.radio(
        "2. Search Results-এর আগে একটি Short Summary পেতে চাই।",
        likert_opts,
        index=None,
        horizontal=True,
        key="sec_c_q2",
    )
    sec_c_q3 = st.radio(
        "3. আমি Research Article পড়তে পছন্দ করি।",
        likert_opts,
        index=None,
        horizontal=True,
        key="sec_c_q3",
    )
    sec_c_q4 = st.radio(
        "4. Information-এর সঙ্গে Example থাকলে বুঝতে সুবিধা হয়।",
        likert_opts,
        index=None,
        horizontal=True,
        key="sec_c_q4",
    )
    sec_c_q5 = st.radio(
        "5. আমি Diagram এবং Table-সহ Information পছন্দ করি।",
        likert_opts,
        index=None,
        horizontal=True,
        key="sec_c_q5",
    )
    sec_c_q6 = st.radio(
        "6. আমি নিজের পছন্দ অনুযায়ী Search Results দেখতে চাই।",
        likert_opts,
        index=None,
        horizontal=True,
        key="sec_c_q6",
    )

    sec_c_responses = [
        sec_c_q1,
        sec_c_q2,
        sec_c_q3,
        sec_c_q4,
        sec_c_q5,
        sec_c_q6,
    ]
    if all(sec_c_responses):
      sec_c_scores = [int(r.split(" - ")[0]) for r in sec_c_responses]
    else:
      sec_c_scores = [0, 0, 0, 0, 0, 0]

  with col_right:
    # ==========================================================================
    # PART 3: USER MODEL DEVELOPMENT (ধাপ ৮ ও ধাপ ৯)
    # ==========================================================================
    st.subheader("🧠 PART 3: Dynamic User Model & Structured User Profile")

    need_cat_short = (
        need_category.split(" (")[0] if need_category else "Not Selected"
    )
    user_condition, personalization_strategy, target_complexity = (
        determine_personalization_strategy(
            user_model_level, need_cat_short, edu_level, need_q2_type
        )
    )

    with st.container(border=True):
      st.markdown(
          f"**৮. Structured User Profile — ID:** `{user_id.strip().upper() if user_id else 'Unassigned'}`"
      )
      profile_table_data = {
          "User Factor / Parameter": [
              "1. Educational Level (User Classification)",
              "2. Knowledge Level & Score (Content Difficulty)",
              "3. Information Need (Search Purpose)",
              "4. User Preference (Content Presentation)",
              "5. Search Behaviour (Search Pattern)",
              "6. Search Experience (Search Support)",
              "7. Subject Interest (Topic Recommendation)",
          ],
          "Captured Value": [
              edu_level if edu_level else "Pending...",
              f"{user_model_level} ({knowledge_pct}%)"
              if all(obj_answers)
              else "Pending...",
              f"{need_cat_short} ({need_q1_purpose if need_q1_purpose else '-'})",
              f"{pref_language if pref_language else '-'} | {pref_reading_style if pref_reading_style else '-'} | {pref_info_format if pref_info_format else '-'}",
              f"Queries: {len(st.session_state.queries_executed)} | Clicked: {len(st.session_state.clicked_docs)}",
              ir_exp if ir_exp else "Pending...",
              subject if subject else "Pending...",
          ],
      }
      st.table(pd.DataFrame(profile_table_data))

      st.success(
          f"⚙️ **৯. Applied Rule-Based Personalization Strategy:**\n"
          f"* **Matched Condition:** `{user_condition}`\n"
          f"* **Personalization Strategy:** `{personalization_strategy}`"
      )

    st.markdown("---")

    # ------------------------------------------
    # Stage 5 & 7: Search Behaviour & IR System
    # ------------------------------------------
    st.subheader("5️⃣ & 7️⃣ Search Behaviour & IR System (Method A: Search Log)")
    query = st.text_input(
        "আপনার অনুসন্ধান বিষয় লিখুন (Search Query):",
        placeholder="যেমন: AI in Library, personalization, user model...",
        key="search_query_box",
    )

    if st.button("🔍 Search Documents", key="btn_search"):
      if not group or not all(obj_answers):
        st.error(
            "⚠️ সার্চ করার আগে বাম পাশের Assigned Experiment Group এবং Stage"
            " 2-এর প্রশ্নগুলো পূরণ করুন।"
        )
      elif not query.strip():
        st.warning("⚠️ অনুগ্রহ করে একটি Search Query লিখুন।")
      else:
        t0 = time.time()
        now_dt = datetime.now()
        search_date = now_dt.strftime("%d/%m/%Y")
        search_time = now_dt.strftime("%I:%M %p")

        st.session_state.queries_executed.append(query.strip())
        query_revision = (
            "Yes" if len(st.session_state.queries_executed) > 1 else "No"
        )

        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(docs_df["Search_Corpus"])
        query_vec = vectorizer.transform([query])
        sim_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

        results_df = docs_df.copy()
        results_df["Base_Score"] = sim_scores

        # Group B হলে PART 3-এর Rule-Based User Model অনুযায়ী র‍্যাঙ্কিং হবে
        if group == "Group B (Personalized IR)":
          level_boost = results_df["Complexity"].apply(
              lambda c: 0.35 if c == target_complexity else 0.0
          )
          results_df["Final_Score"] = results_df["Base_Score"] + level_boost
        else:
          results_df["Final_Score"] = results_df["Base_Score"]

        matched_df = results_df[results_df["Base_Score"] > 0.01].sort_values(
            by="Final_Score", ascending=False
        )
        num_results = (
            len(matched_df) if len(matched_df) > 0 else len(results_df)
        )
        top_results = (
            matched_df.head(5)
            if len(matched_df) > 0
            else results_df.sort_values(
                by="Final_Score", ascending=False
            ).head(5)
        )

        response_time_ms = round((time.time() - t0) * 1000, 2)
        precision_at_5 = round(
            sum(top_results["Base_Score"] > 0.05) / 5, 2
        )
        time_spent_min = round(
            (time.time() - st.session_state.session_start) / 60, 2
        )

        st.session_state.last_num_results = num_results
        st.session_state.last_search_results = top_results
        st.session_state.last_perf_metrics = {
            "response_ms": response_time_ms,
            "precision": precision_at_5,
            "date": search_date,
            "time": search_time,
            "revision": query_revision,
        }

        append_to_csv(
            SEARCH_LOG_FILE,
            {
                "User_ID": user_id.strip().upper() if user_id else "Unknown",
                "Group": group,
                "Applied_User_Rule": user_condition,
                "Search_Query": query.strip(),
                "Search_Date": search_date,
                "Search_Time": search_time,
                "Number_of_Results": num_results,
                "Selected_Document": st.session_state.selected_doc,
                "Time_Spent_Min": time_spent_min,
                "Query_Revision": query_revision,
                "Clicked_Documents_Count": len(
                    set(st.session_state.clicked_docs)
                ),
                "System_Response_ms": response_time_ms,
                "Precision_at_5": precision_at_5,
            },
        )

    if not st.session_state.last_search_results.empty:
      m = st.session_state.last_perf_metrics
      st.caption(
          f"⚙️ System Log: Date = {m.get('date')} | Time = {m.get('time')} |"
          f" Number of Results = {st.session_state.last_num_results} | Query"
          f" Revision = {m.get('revision')} | Response ="
          f" {m.get('response_ms')} ms"
      )

      for idx, row in st.session_state.last_search_results.iterrows():
        with st.expander(
            f"📄 [{row['Doc_ID']}] {row['Title']}  |  Level:"
            f" {row['Complexity']}",
            expanded=True,
        ):
          st.write(f"**Authors:** {row['Authors']}")

          if group == "Group B (Personalized IR)":
            st.success(
                f"💡 **Personalized Strategy ({personalization_strategy}):**"
                f" {row['Summary']}"
            )
            if row["Key_Findings"]:
              st.info(f"🎯 **Key Findings:** {row['Key_Findings']}")
            if row["Methodology"] and target_complexity in [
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
              key=f"sel_{row['Doc_ID']}",
          ):
            doc_label = f"{row['Doc_ID']} ({row['Title'][:30]}...)"
            st.session_state.selected_doc = doc_label
            if row["Doc_ID"] not in st.session_state.clicked_docs:
              st.session_state.clicked_docs.append(row["Doc_ID"])

            now_click = datetime.now()
            time_spent_now = round(
                (time.time() - st.session_state.session_start) / 60, 2
            )
            last_q = (
                st.session_state.queries_executed[-1]
                if st.session_state.queries_executed
                else ""
            )
            rev_now = (
                "Yes" if len(st.session_state.queries_executed) > 1 else "No"
            )

            append_to_csv(
                SEARCH_LOG_FILE,
                {
                    "User_ID": (
                        user_id.strip().upper() if user_id else "Unknown"
                    ),
                    "Group": group if group else "Unknown",
                    "Applied_User_Rule": user_condition,
                    "Search_Query": last_q,
                    "Search_Date": now_click.strftime("%d/%m/%Y"),
                    "Search_Time": now_click.strftime("%I:%M %p"),
                    "Number_of_Results": st.session_state.last_num_results,
                    "Selected_Document": doc_label,
                    "Time_Spent_Min": time_spent_now,
                    "Query_Revision": rev_now,
                    "Clicked_Documents_Count": len(
                        set(st.session_state.clicked_docs)
                    ),
                    "System_Response_ms": m.get("response_ms", 0),
                    "Precision_at_5": m.get("precision", 0),
                },
            )
            st.success(
                f"📌 Selected: **{row['Doc_ID']}** | Total Clicked Documents:"
                f" **{len(st.session_state.clicked_docs)}**"
            )

    st.markdown("---")

    # Stage 6: Existing IR Features Checklist
    st.subheader("6️⃣ Existing IR Features Evaluation (Checklist)")
    c1, c2 = st.columns(2)
    with c1:
      f1 = st.checkbox("Keyword Search কার্যকর ছিল", value=False, key="chk_f1")
      f2 = st.checkbox(
          "Relevance Ranking সঠিক ছিল", value=False, key="chk_f2"
      )
    with c2:
      f3 = st.checkbox(
          "Summary উপস্থাপনা সহজবোধ্য ছিল", value=False, key="chk_f3"
      )
      f4 = st.checkbox(
          "তথ্য খুঁজে পেতে কম সময় লেগেছে", value=False, key="chk_f4"
      )
    ir_feature_score = sum([f1, f2, f3, f4])

    # Stage 8 & 10: Understanding & Application Tests
    st.subheader("8️⃣ & 🔟 Information Assimilation Evaluation")
    understanding_ans = st.text_area(
        "8️⃣ Understanding (Comprehension Test): পঠিত PDF ডকুমেন্টগুলোর মূল"
        " বক্তব্য নিজের ভাষায় লিখুন:",
        key="und_text",
    )
    understanding_score = st.number_input(
        "Understanding Score (Evaluated 0–20)",
        min_value=0.0,
        max_value=20.0,
        value=None,
        placeholder="0 - 20",
        key="und_score",
    )

    application_ans = st.text_area(
        "🔟 Application (Practical Test): বাস্তব গ্রন্থাগার পরিষেবায় এই"
        " জ্ঞান কীভাবে প্রয়োগ করবেন?",
        key="app_text",
    )
    application_score = st.number_input(
        "Application Score (Evaluated 0–10)",
        min_value=0.0,
        max_value=10.0,
        value=None,
        placeholder="0 - 10",
        key="app_score",
    )

    # Stage 11 & 12: Satisfaction & User Opinions
    st.subheader("1️⃣1️⃣ & 1️⃣2️⃣ User Experience & Interview Feedback")
    satisfaction_opt = st.radio(
        "11. Overall System Satisfaction (1–5)",
        [
            "1 - Very Dissatisfied",
            "2 - Dissatisfied",
            "3 - Neutral",
            "4 - Satisfied",
            "5 - Very Satisfied",
        ],
        index=None,
        horizontal=True,
        key="sat_radio",
    )
    interview_opinion = st.text_area(
        "12. User Opinions (Qualitative Feedback): সিস্টেমটি ব্যবহারের"
        " অভিজ্ঞতা ও পরামর্শ লিখুন:",
        key="int_opinion",
    )

    # চূড়ান্ত সংরক্ষণ বাটন (Master Data + PART 3 Structured User Profile সেভ)
    if st.button(
        "✅ Submit & Save Complete Research Data (Stages 1–12 & User Model)",
        type="primary",
        key="btn_submit_master",
    ):
      required_fields = [
          user_id,
          group,
          edu_level,
          subject,
          age_group,
          internet_usage,
          ir_exp,
          acad_db_usage,
          dig_lib_usage,
          all(sa_responses),
          all(obj_answers),
          need_category,
          need_q1_purpose,
          need_q2_type,
          need_q3_depth,
          need_q4_problem,
          pref_doc_type,
          pref_language,
          pref_reading_style,
          pref_info_format,
          pref_doc_length,
          pref_presentation,
          all(sec_c_responses),
          satisfaction_opt,
      ]

      if not all(required_fields):
        st.error(
            "❌ সবকটি বাধ্যতামূলক প্রশ্ন (Section A, Stage 2, Section B, Stage"
            " 4 Section C এবং Stage 11) সিলেক্ট করা হয়নি। অনুগ্রহ করে সব অপশন"
            " ক্লিক করে পূরণ করুন।"
        )
      else:
        clean_uid = user_id.strip().upper()
        now_submit = datetime.now()
        total_time_min = round(
            (time.time() - st.session_state.session_start) / 60, 2
        )
        query_rev_final = (
            "Yes" if len(st.session_state.queries_executed) > 1 else "No"
        )

        # ১. PART 3: Structured User Profile সংরক্ষণ (ধাপ ৮ ও ধাপ ৯)
        user_profile_record = {
            "User_ID": clean_uid,
            "Group": group,
            "Param1_Educational_Level": edu_level,
            "Param2_Knowledge_Level": user_model_level,
            "Param2_Knowledge_Score_Pct": knowledge_pct,
            "Param3_Information_Need": need_cat_short,
            "Param4_Preferred_Language": pref_language,
            "Param4_Preferred_Content": need_q2_type,
            "Param4_Reading_Preference": pref_reading_style,
            "Param4_Presentation_Format": f"{pref_info_format} ({pref_presentation})",
            "Param5_Search_Queries_Count": len(
                st.session_state.queries_executed
            ),
            "Param5_Clicked_Docs_Count": len(st.session_state.clicked_docs),
            "Param6_Search_Experience": ir_exp,
            "Param7_Subject_Interest": subject,
            "Rule_User_Condition": user_condition,
            "Rule_Personalization_Strategy": personalization_strategy,
            "Created_Timestamp": now_submit.strftime("%Y-%m-%d %H:%M:%S"),
        }
        append_to_csv(USER_PROFILE_FILE, user_profile_record)

        # ২. সম্পূর্ণ Master Dataset সংরক্ষণ
        master_record = {
            "User_ID": clean_uid,
            "Group": group,
            "1_Educational_Qualification": edu_level,
            "1_Subject_Specialization": subject,
            "1_Age_Group": age_group,
            "1_Internet_Usage": internet_usage,
            "1_Search_Engine_Experience": ir_exp,
            "1_Academic_Database_Usage": acad_db_usage,
            "1_Digital_Library_Usage": dig_lib_usage,
            "2_SA_Q1_AI_General": sa_scores[0],
            "2_SA_Q2_AI_Library": sa_scores[1],
            "2_SA_Q3_AI_IR_Usage": sa_scores[2],
            "2_SA_Q4_AI_Recommender": sa_scores[3],
            "2_SA_Q5_AI_vs_ML": sa_scores[4],
            "2_Self_Assessment_Mean": sa_mean,
            "2_Self_Assessment_Pct": sa_pct,
            "2_Objective_Knowledge_Pct": knowledge_pct,
            "2_User_Model_Level": user_model_level,
            "3_Primary_Need_Category": need_cat_short,
            "3_Q1_Search_Purpose": need_q1_purpose,
            "3_Q2_Preferred_Info_Type": need_q2_type,
            "3_Q3_Required_Depth": need_q3_depth,
            "3_Q4_Main_Search_Problem": need_q4_problem,
            "4_Pref_Document_Type": pref_doc_type,
            "4_Pref_Language": pref_language,
            "4_Pref_Reading_Style": pref_reading_style,
            "4_Pref_Information_Format": pref_info_format,
            "4_Pref_Document_Length": pref_doc_length,
            "4_Pref_Presentation": pref_presentation,
            "4_SecC_Q1_Simple_Lang": sec_c_scores[0],
            "4_SecC_Q2_Short_Summary": sec_c_scores[1],
            "4_SecC_Q3_Research_Article": sec_c_scores[2],
            "4_SecC_Q4_With_Examples": sec_c_scores[3],
            "4_SecC_Q5_Diagram_Table": sec_c_scores[4],
            "4_SecC_Q6_Personalized_Results": sec_c_scores[5],
            "Part3_User_Condition": user_condition,
            "Part3_Personalization_Strategy": personalization_strategy,
            "5_Search_Queries_List": " | ".join(
                st.session_state.queries_executed
            ),
            "5_Total_Queries": len(st.session_state.queries_executed),
            "5_Search_Date": now_submit.strftime("%d/%m/%Y"),
            "5_Search_Time": now_submit.strftime("%I:%M %p"),
            "5_Number_of_Results": st.session_state.last_num_results,
            "5_Selected_Document": st.session_state.selected_doc,
            "5_Time_Spent_Min": total_time_min,
            "5_Query_Revision": query_rev_final,
            "5_Clicked_Documents_List": ",".join(
                st.session_state.clicked_docs
            ),
            "5_Clicked_Documents_Count": len(st.session_state.clicked_docs),
            "6_IR_Features_Score": ir_feature_score,
            "8_Understanding_Text": understanding_ans,
            "8_Understanding_Score": understanding_score or 0.0,
            "10_Application_Text": application_ans,
            "10_Application_Score": application_score or 0.0,
            "11_Satisfaction_Score": int(satisfaction_opt.split(" - ")[0]),
            "12_Interview_Opinion": interview_opinion,
        }
        append_to_csv(MASTER_FILE, master_record)
        st.success(
            f"🎉 {clean_uid}-এর সম্পূর্ণ ডেটা '{MASTER_FILE}' এবং"
            f" '{USER_PROFILE_FILE}' ফাইলে সংরক্ষিত হয়েছে!"
        )

# ==============================================================================
# TAB 2: STAGE 9 - DELAYED RETENTION TEST
# ==============================================================================
with tab_retention:
  st.subheader("9️⃣ Delayed Retention Test (৭ দিন পর পূরণীয়)")
  ret_user_id = st.text_input(
      "Participant User ID (যেমন: U01)",
      placeholder="U01",
      key="ret_user_id",
  )
  days_gap = st.number_input(
      "মূল পরীক্ষার পর কত দিন অতিবাহিত হয়েছে?", 1, 30, 7, key="ret_days"
  )
  recall_ans = st.text_area(
      "গত সপ্তাহে পঠিত PDF ডকুমেন্টগুলোর প্রধান ফলাফল ও ধারণা স্মৃতি থেকে লিখুন:",
      key="ret_recall",
  )
  retention_score = st.number_input(
      "Retention Score (0–20)",
      min_value=0.0,
      max_value=20.0,
      value=None,
      placeholder="0 - 20",
      key="ret_score",
  )

  if st.button("💾 Save Retention Data", key="btn_save_retention"):
    if not ret_user_id:
      st.error("⚠️ অনুগ্রহ করে Participant User ID লিখুন।")
    else:
      append_to_csv(
          RETENTION_FILE,
          {
              "User_ID": ret_user_id.strip().upper(),
              "Days_After_Test": days_gap,
              "Recall_Response": recall_ans,
              "9_Retention_Score": retention_score or 0.0,
              "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
          },
      )
      st.success(
          f"✅ {ret_user_id.strip().upper()}-এর Retention ডেটা"
          f" '{RETENTION_FILE}'-এ সংরক্ষিত হয়েছে!"
      )

# ==============================================================================
# TAB 3: RESEARCHER DASHBOARD & EXPORT
# ==============================================================================
with tab_admin:
  st.subheader("📥 Download Collected Research CSV Files")

  for label, fname in [
      ("Master Dataset (Stages 1–12)", MASTER_FILE),
      ("PART 3: Structured User Profiles (U01, U02...)", USER_PROFILE_FILE),
      ("Stage 5: Search Behaviour Logs (Method A)", SEARCH_LOG_FILE),
      ("Delayed Retention Data (Stage 9)", RETENTION_FILE),
  ]:
    if os.path.exists(fname):
      df_temp = pd.read_csv(fname)
      st.write(f"**{label}** — মোট রেকর্ড: {len(df_temp)}")
      st.dataframe(df_temp.tail(5), use_container_width=True)
      st.download_button(
          label=f"⬇️ Download {fname}",
          data=df_temp.to_csv(index=False).encode("utf-8-sig"),
          file_name=fname,
          mime="text/csv",
          key=f"dl_{fname}",
      )

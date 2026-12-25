from datetime import datetime
import os
import time
from google.oauth2.service_account import Credentials
import gspread
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

st.set_page_config(page_title="SmartLib PhD Research System", layout="wide")

# ==========================================
# ১. ফাইল ও Google Sheets কনফিগারেশন
# ==========================================
DOCS_FILE = "documents.csv"
GOOGLE_SHEET_NAME = "SmartLib_PhD_Data"

MASTER_FILE = "phd_12_stage_master_data.csv"
USER_PROFILE_FILE = "part3_user_profiles.csv"
SEARCH_LOG_FILE = "stage5_search_behaviour_log.csv"
RETENTION_FILE = "stage9_delayed_retention_data.csv"

SHEET_TAB_MAP = {
    MASTER_FILE: "Master_Data",
    USER_PROFILE_FILE: "User_Profiles",
    SEARCH_LOG_FILE: "Search_Logs",
    RETENTION_FILE: "Delayed_Retention",
}

TASK_DURATION_SEC = 10 * 60
FIXED_TASK_TITLE = "Task 1: Artificial Intelligence in Library Services"
FIXED_TASK_PROMPT = (
    "প্রশ্ন: Academic Library-তে Artificial Intelligence কীভাবে ব্যবহার"
    " করা যায় এবং এর প্রধান সুবিধাগুলো কী কী?"
)


@st.cache_resource
def init_gsheet_client():
  """Streamlit Secrets থেকে Google Sheets কানেকশন তৈরি করে"""
  try:
    if "gcp_service_account" not in st.secrets:
      return None
    scopes = [
        "https://googleapis.com",
        "https://googleapis.com",
    ]
    creds = Credentials.from_service_account_info(
        dict(st.secrets["gcp_service_account"]), scopes=scopes
    )
    client = gspread.authorize(creds)
    return client.open(GOOGLE_SHEET_NAME)
  except Exception:
    return None


def safe_read_csv(filename):
  if not os.path.exists(filename):
    return pd.DataFrame()
  try:
    return pd.read_csv(filename, on_bad_lines="skip")
  except Exception:
    return pd.DataFrame()


def save_research_data(filename, data_dict):
  """একইসাথে লোকাল CSV এবং Google Sheets-এ স্থায়ীভাবে ডেটা সেভ করে"""
  new_df = pd.DataFrame([data_dict])

  # ১. লোকাল CSV ব্যাকআপ সেভ
  if os.path.exists(filename):
    old_df = safe_read_csv(filename)
    if not old_df.empty:
      combined_df = pd.concat([old_df, new_df], ignore_index=True)
      combined_df.to_csv(filename, index=False, encoding="utf-8-sig")
    else:
      new_df.to_csv(filename, index=False, encoding="utf-8-sig")
  else:
    new_df.to_csv(filename, index=False, encoding="utf-8-sig")

  # ২. Google Sheets-এ স্থায়ীভাবে সেভ
  spreadsheet = init_gsheet_client()
  if spreadsheet is not None:
    try:
      tab_name = SHEET_TAB_MAP.get(filename, "Master_Data")
      try:
        worksheet = spreadsheet.worksheet(tab_name)
      except gspread.WorksheetNotFound:
        worksheet = spreadsheet.add_worksheet(
            title=tab_name, rows="1000", cols="60"
        )

      existing_values = worksheet.get_all_values()
      clean_row = [
          "" if pd.isna(v) else str(v) for v in new_df.iloc[0].tolist()
      ]
      headers = list(new_df.columns)

      if not existing_values:
        worksheet.append_row(headers, value_input_option="USER_ENTERED")
        worksheet.append_row(clean_row, value_input_option="USER_ENTERED")
      else:
        sheet_headers = existing_values[0]
        if len(headers) > len(sheet_headers):
          worksheet.update("A1", [headers])
          sheet_headers = headers
        aligned_row = [
            "" if pd.isna(data_dict.get(col, "")) else str(data_dict.get(col, ""))
            for col in sheet_headers
        ]
        worksheet.append_row(aligned_row, value_input_option="USER_ENTERED")
    except Exception as e:
      st.warning(f"⚠️ Google Sheet Sync Notice: {e}")


@st.cache_data
def load_local_documents(filepath):
  if not os.path.exists(filepath):
    return pd.DataFrame()

  df = pd.read_csv(filepath, on_bad_lines="skip")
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
  standardized["Year"] = (
      df[col_map["year"]].fillna("") if "year" in col_map else ""
  )
  standardized["Complexity"] = (
      df[col_map["complexity"]].fillna("Intermediate")
      if "complexity" in col_map
      else "Intermediate"
  )
  standardized["Language"] = (
      df[col_map["language"]].fillna("English")
      if "language" in col_map
      else "English"
  )
  standardized["Document_Type"] = (
      df[col_map["document_type"]].fillna("PDF")
      if "document_type" in col_map
      else "PDF"
  )
  standardized["Reading_Style"] = (
      df[col_map["reading_style"]].fillna("Simple")
      if "reading_style" in col_map
      else "Simple"
  )
  standardized["Information_Format"] = (
      df[col_map["information_format"]].fillna("Summary")
      if "information_format" in col_map
      else "Summary"
  )
  standardized["Document_Length"] = (
      df[col_map["document_length"]].fillna("Medium")
      if "document_length" in col_map
      else "Medium"
  )
  standardized["Presentation"] = (
      df[col_map["presentation"]].fillna("Text")
      if "presentation" in col_map
      else "Text"
  )
  standardized["Need_Category"] = (
      df[col_map["need_category"]].fillna("Learning Need")
      if "need_category" in col_map
      else "Learning Need"
  )
  standardized["Subject_Interest"] = (
      df[col_map["subject_interest"]].fillna("Library & Info Science")
      if "subject_interest" in col_map
      else "Library & Info Science"
  )
  standardized["Abstract"] = (
      df[col_map["abstract"]].fillna("")
      if "abstract" in col_map
      else standardized["Title"]
  )

  sum_col = (
      col_map.get("simplified_summary")
      or col_map.get("beginner_summary")
      or col_map.get("summary")
  )
  standardized["Summary"] = (
      df[sum_col].fillna(standardized["Abstract"].str[:250] + "...")
      if sum_col
      else standardized["Abstract"].str[:250] + "..."
  )
  standardized["Key_Findings"] = (
      df[col_map["key_findings"]].fillna("")
      if "key_findings" in col_map
      else ""
  )
  standardized["Methodology"] = (
      df[col_map["methodology"]].fillna("")
      if "methodology" in col_map
      else ""
  )

  standardized["Search_Corpus"] = (
      standardized["Title"].astype(str)
      + " "
      + standardized["Abstract"].astype(str)
      + " "
      + standardized["Summary"].astype(str)
      + " "
      + standardized["Subject_Interest"].astype(str)
  )
  return standardized


def get_saved_user_profile(user_id):
  df_prof = safe_read_csv(USER_PROFILE_FILE)
  if not df_prof.empty and "User_ID" in df_prof.columns:
    matched = df_prof[
        df_prof["User_ID"].astype(str).str.strip().str.upper()
        == user_id.strip().upper()
    ]
    if not matched.empty:
      return matched.iloc[-1].to_dict()
  return st.session_state.user_profile_data


def determine_personalization_strategy(
    knowledge_level, need_cat_short, edu_level, preferred_info_type
):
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

  if preferred_info_type:
    strategy = f"{strategy} (Preferred: {preferred_info_type})"

  return condition, strategy, target_complexity


def compute_personalized_score(row, base_sim, profile):
  bonus = 0.0
  if str(row["Complexity"]).strip() == str(
      profile.get("Target_Complexity", "")
  ).strip():
    bonus += 0.25
  if str(row["Language"]).strip() == str(
      profile.get("Param4_Preferred_Language", "")
  ).strip():
    bonus += 0.20
  if str(row["Document_Type"]).strip() == str(
      profile.get("Param4_Document_Type", "")
  ).strip():
    bonus += 0.10
  if str(row["Reading_Style"]).strip() == str(
      profile.get("Param4_Reading_Preference", "")
  ).strip():
    bonus += 0.10
  if str(row["Information_Format"]).strip() == str(
      profile.get("Param4_Information_Format", "")
  ).strip():
    bonus += 0.10
  if str(row["Document_Length"]).strip() == str(
      profile.get("Param4_Document_Length", "")
  ).strip():
    bonus += 0.05
  if str(row["Presentation"]).strip() == str(
      profile.get("Param4_Presentation", "")
  ).strip():
    bonus += 0.05
  if str(row["Need_Category"]).strip() == str(
      profile.get("Param3_Information_Need", "")
  ).strip():
    bonus += 0.10
  if str(row["Subject_Interest"]).strip() == str(
      profile.get("Param7_Subject_Interest", "")
  ).strip():
    bonus += 0.10
  return base_sim + bonus


# ==========================================
# Session State ইনিশিয়ালাইজেশন
# ==========================================
if "current_step" not in st.session_state:
  st.session_state.current_step = 1
if "user_profile_data" not in st.session_state:
  st.session_state.user_profile_data = {}
if "session_start" not in st.session_state:
  st.session_state.session_start = time.time()
if "task_start_time" not in st.session_state:
  st.session_state.task_start_time = None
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

gs_client = init_gsheet_client()
if gs_client is not None:
  st.caption(
      "🟢 **Cloud Database Status:** Connected to Google Sheets"
      f" (`{GOOGLE_SHEET_NAME}`) — Auto-Sync Active"
  )
else:
  st.caption(
      "🟡 **Storage Status:** Local CSV Backup Mode (Configure Streamlit"
      " Secrets to enable Google Sheets Auto-Sync)"
  )

tab_main, tab_retention, tab_admin = st.tabs([
    "🔬 Main Experiment (Step-by-Step Workflow)",
    "⏳ Delayed Retention Test (7 Days Later)",
    "📊 Researcher Dashboard & CSV Export",
])

# ==============================================================================
# TAB 1: STEP-BY-STEP MAIN EXPERIMENT
# ==============================================================================
with tab_main:
  step = st.session_state.current_step
  st.progress(step / 3)
  s1_col, s2_col, s3_col = st.columns(3)
  s1_col.markdown(
      f"**{'🟢' if step >= 1 else '⚪'} Step 1:** User Profiling (Stages 1–4)"
  )
  s2_col.markdown(
      f"**{'🟢' if step >= 2 else '⚪'} Step 2:** Search Task & IR System"
  )
  s3_col.markdown(
      f"**{'🟢' if step == 3 else '⚪'} Step 3:** Assimilation Evaluation"
      " (PART 6)"
  )
  st.markdown("---")

  # ============================================================================
  # STEP 1: STAGES 1 TO 4
  # ============================================================================
  if st.session_state.current_step == 1:
    st.header("📋 Step 1: User Profiling & Preferences (Stages 1–4)")
    st.info(
        "অনুগ্রহ করে নিচের ১ থেকে ৪ নম্বর ধাপের সব প্রশ্ন পূরণ করে সাবমিট করুন।"
        " সাবমিট করার পর সার্চ সিস্টেম চালু হবে।"
    )

    st.subheader("1️⃣ Questionnaire – Section A: User Background")
    st.caption(
        "🔒 Privacy Notice: আসল নাম ব্যবহার করবেন না। কেবল U01, U02, USER2-এর"
        " মতো Unique User ID ব্যবহার করুন।"
    )
    c_id, c_grp = st.columns(2)
    with c_id:
      user_id = st.text_input(
          "Unique User ID (যেমন: U01, U02, USER2)",
          placeholder="U01",
          key="main_user_id",
      )
    with c_grp:
      group = st.selectbox(
          "Assigned Experiment Group",
          ["Group A (Traditional IR)", "Group B (Personalized IR)"],
          index=None,
          placeholder="Select Group...",
          key="main_group",
      )

    c_a1, c_a2, c_a3 = st.columns(3)
    with c_a1:
      edu_level = st.selectbox(
          "1. Educational Qualification",
          ["UG", "PG", "Research Scholar", "Professional"],
          index=None,
          placeholder="Select Qualification...",
          key="sec_a_edu",
      )
    with c_a2:
      subject = st.selectbox(
          "2. Subject Specialization",
          [
              "Library & Info Science",
              "Science",
              "Arts",
              "Commerce",
              "Social Science",
          ],
          index=None,
          placeholder="Select Subject...",
          key="sec_a_sub",
      )
    with c_a3:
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

    st.subheader("2️⃣ User Knowledge Level Measurement")
    st.markdown(
        "**Method A: Self-Assessment Questionnaire (বিষয়: Artificial"
        " Intelligence in Library Services)**"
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

    st.markdown("---")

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

    st.subheader("4️⃣ User Preferences Collection")
    st.markdown("**Part A: Information Presentation Parameters**")
    p_col1, p_col2, p_col3 = st.columns(3)
    with p_col1:
      pref_doc_type = st.selectbox(
          "Document Type",
          ["PDF", "Article", "Book", "Video"],
          index=None,
          placeholder="Select Type...",
          key="pref_param_doctype",
      )
      pref_language = st.selectbox(
          "Language",
          ["Bengali", "English", "Hindi"],
          index=None,
          placeholder="Select Language...",
          key="pref_param_lang",
      )
    with p_col2:
      pref_reading_style = st.selectbox(
          "Reading Style",
          ["Simple", "Technical"],
          index=None,
          placeholder="Select Style...",
          key="pref_param_style",
      )
      pref_info_format = st.selectbox(
          "Information Format",
          ["Summary", "Full Text"],
          index=None,
          placeholder="Select Format...",
          key="pref_param_format",
      )
    with p_col3:
      pref_doc_length = st.selectbox(
          "Document Length",
          ["Short", "Medium", "Long"],
          index=None,
          placeholder="Select Length...",
          key="pref_param_length",
      )
      pref_presentation = st.selectbox(
          "Presentation",
          ["Text", "Table", "Diagram"],
          index=None,
          placeholder="Select Presentation...",
          key="pref_param_pres",
      )

    st.markdown("**Part B: Questionnaire – Section C (5-Point Likert Scale)**")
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

    sa_responses = [sa_1, sa_2, sa_3, sa_4, sa_5]
    obj_answers = [q1, q2, q3]
    sec_c_responses = [
        sec_c_q1,
        sec_c_q2,
        sec_c_q3,
        sec_c_q4,
        sec_c_q5,
        sec_c_q6,
    ]

    if st.button(
        "✅ Submit Stages 1–4 & Proceed to Search Task ➔",
        type="primary",
        key="btn_step1_submit",
    ):
      required_step1 = [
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
      ]

      if not all(required_step1):
        st.error(
            "❌ সবকটি প্রশ্ন পূরণ করা হয়নি! অনুগ্রহ করে Stages 1 থেকে 4-এর সব"
            " অপশন সিলেক্ট করে তারপর সাবমিট করুন।"
        )
      else:
        clean_uid = user_id.strip().upper()
        sa_scores = [int(r.split(" - ")[0]) for r in sa_responses]
        sa_mean = round(sum(sa_scores) / 5, 2)
        sa_pct = round((sum(sa_scores) / 25) * 100, 1)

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

        need_cat_short = need_category.split(" (")[0]
        user_condition, personalization_strategy, target_complexity = (
            determine_personalization_strategy(
                user_model_level, need_cat_short, edu_level, need_q2_type
            )
        )
        sec_c_scores = [int(r.split(" - ")[0]) for r in sec_c_responses]

        profile_csv_record = {
            "User_ID": clean_uid,
            "Group": group,
            "Param1_Educational_Level": edu_level,
            "Param2_Knowledge_Level": user_model_level,
            "Param2_Knowledge_Score_Pct": knowledge_pct,
            "Param3_Information_Need": need_cat_short,
            "Param4_Document_Type": pref_doc_type,
            "Param4_Preferred_Language": pref_language,
            "Param4_Preferred_Content": need_q2_type,
            "Param4_Reading_Preference": pref_reading_style,
            "Param4_Information_Format": pref_info_format,
            "Param4_Document_Length": pref_doc_length,
            "Param4_Presentation": pref_presentation,
            "Param6_Search_Experience": ir_exp,
            "Param7_Subject_Interest": subject,
            "Target_Complexity": target_complexity,
            "Rule_User_Condition": user_condition,
            "Rule_Personalization_Strategy": personalization_strategy,
            "Created_Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        save_research_data(USER_PROFILE_FILE, profile_csv_record)

        st.session_state.user_profile_data = {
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
        }

        st.session_state.current_step = 2
        st.rerun()

  # ============================================================================
  # STEP 2: FIXED SEARCH TASK + CSV USER PROFILE BASED SEARCH RESULTS
  # ============================================================================
  elif st.session_state.current_step == 2:
    up = st.session_state.user_profile_data
    clean_uid = up["User_ID"]
    group = up["Group"]

    saved_profile = get_saved_user_profile(clean_uid)
    target_complexity = saved_profile.get("Target_Complexity", "Intermediate")
    user_condition = saved_profile.get(
        "Rule_User_Condition", up["Part3_User_Condition"]
    )
    pref_format_saved = saved_profile.get(
        "Param4_Information_Format", up["4_Pref_Information_Format"]
    )

    st.success(
        f"✅ **Step 1 Completed!** `{clean_uid}`-এর তথ্য সংরক্ষিত হয়েছে। এখন"
        " নিচের নির্ধারিত Search Task-টি সম্পন্ন করুন।"
    )

    st.subheader("🎯 PART 5: Assigned Academic Search Task & Timer")
    st.warning(
        f"📌 **{FIXED_TASK_TITLE}**\n\n{FIXED_TASK_PROMPT}\n\n"
        "*(নির্ধারিত সময়সীমা: ১০ মিনিট)*"
    )

    t_col1, t_col2 = st.columns([1, 2])
    with t_col1:
      if st.button("⏱️ Start / Reset 10-Min Timer", key="btn_start_timer"):
        st.session_state.task_start_time = time.time()

    with t_col2:
      if st.session_state.task_start_time is not None:
        elapsed_task_sec = int(time.time() - st.session_state.task_start_time)
        remaining_sec = max(TASK_DURATION_SEC - elapsed_task_sec, 0)
        mins, secs = divmod(remaining_sec, 60)
        if remaining_sec > 0:
          st.info(f"⏳ **Remaining Task Time:** `{mins:02d}:{secs:02d}`")
        else:
          st.error("⏰ **Time Up!** নির্ধারিত ১০ মিনিট শেষ হয়েছে।")
      else:
        st.caption("টাস্ক শুরু করার আগে বাটনে ক্লিক করে ১০ মিনিটের টাইমার চালু করুন।")

    st.markdown("---")

    st.subheader("5️⃣ & 7️⃣ Information Retrieval Search System")
    query = st.text_input(
        "আপনার অনুসন্ধান বিষয় লিখুন (Search Query):",
        placeholder="যেমন: Artificial Intelligence in Library Services...",
        key="search_query_box",
    )

    if st.button("🔍 Search Documents", key="btn_search"):
      if not query.strip():
        st.warning("⚠️ অনুগ্রহ করে একটি Search Query লিখুন।")
      else:
        if st.session_state.task_start_time is None:
          st.session_state.task_start_time = time.time()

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

        if group == "Group B (Personalized IR)":
          results_df["Final_Score"] = results_df.apply(
              lambda r: compute_personalized_score(
                  r, r["Base_Score"], saved_profile
              ),
              axis=1,
          )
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
            (time.time() - st.session_state.task_start_time) / 60, 2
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

        save_research_data(
            SEARCH_LOG_FILE,
            {
                "User_ID": clean_uid,
                "Group": group,
                "Assigned_Task": FIXED_TASK_TITLE,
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
          f"⚙️ Search Info: Results Found = {st.session_state.last_num_results}"
          f" | Response Time = {m.get('response_ms')} ms"
      )

      for idx, row in st.session_state.last_search_results.iterrows():
        with st.expander(
            f"📄 [{row['Doc_ID']}] {row['Title']}  |  {row['Language']} |"
            f" {row['Document_Type']} ({row['Complexity']})",
            expanded=True,
        ):
          st.write(
              f"**Authors:** {row['Authors']} ({row['Year']}) | **Format:**"
              f" {row['Presentation']} | **Length:** {row['Document_Length']}"
          )

          if group == "Group B (Personalized IR)":
            st.success(f"💡 **Simplified Summary:** {row['Summary']}")
            if row["Key_Findings"]:
              st.info(f"🎯 **Key Findings:** {row['Key_Findings']}")
            if row["Methodology"] and target_complexity in [
                "Intermediate",
                "Advanced",
            ]:
              st.write(f"🔬 **Methodology:** {row['Methodology']}")
            if pref_format_saved == "Full Text":
              st.write(f"**Full Abstract:** {row['Abstract']}")
            else:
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
            base_t = (
                st.session_state.task_start_time
                if st.session_state.task_start_time
                else st.session_state.session_start
            )
            time_spent_now = round((time.time() - base_t) / 60, 2)
            last_q = (
                st.session_state.queries_executed[-1]
                if st.session_state.queries_executed
                else ""
            )
            rev_now = (
                "Yes" if len(st.session_state.queries_executed) > 1 else "No"
            )

            save_research_data(
                SEARCH_LOG_FILE,
                {
                    "User_ID": clean_uid,
                    "Group": group,
                    "Assigned_Task": FIXED_TASK_TITLE,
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
                f"📌 Selected: **{row['Doc_ID']}** | Total Read Documents:"
                f" **{len(st.session_state.clicked_docs)}**"
            )

    st.markdown("---")
    nav1, nav2 = st.columns([1, 2])
    with nav1:
      if st.button("⬅️ Back to Step 1 (Edit Profile)", key="btn_back_step1"):
        st.session_state.current_step = 1
        st.rerun()
    with nav2:
      if st.button(
          "📘 Finish Reading & Proceed to Post-Test Evaluation (Step 3) ➔",
          type="primary",
          key="btn_goto_step3",
      ):
        if len(st.session_state.clicked_docs) == 0:
          st.error(
              "⚠️ পরবর্তী ধাপে যাওয়ার আগে অন্তত ১টি Document সার্চ করে **Select &"
              " Read Document** বাটনে ক্লিক করুন।"
          )
        else:
          st.session_state.current_step = 3
          st.rerun()

  # ============================================================================
  # STEP 3: EXISTING IR EVALUATION & PART 6 INFORMATION ASSIMILATION
  # ============================================================================
  elif st.session_state.current_step == 3:
    up = st.session_state.user_profile_data
    clean_uid = up["User_ID"]
    group = up["Group"]

    st.header(
        f"📘 Step 3: Information Assimilation & System Evaluation ({clean_uid})"
    )
    st.info(
        "আপনি ডকুমেন্টগুলো পড়া শেষ করেছেন। এখন নিচের মূল্যায়ন প্রশ্নগুলো পূরণ"
        " করে চূড়ান্ত সাবমিট করুন।"
    )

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

    st.markdown("---")

    st.subheader(
        "1️⃣3️⃣ Understanding Measurement (Topic: AI in Academic Libraries)"
    )
    u_mcq1 = st.radio(
        "MCQ 1. Academic Library-তে AI-ভিত্তিক Personalized IR-এর প্রধান"
        " সুবিধা কী?",
        [
            "সব ব্যবহারকারীকে একই তালিকা দেখানো",
            "ব্যবহারকারীর জ্ঞান ও প্রয়োজন অনুযায়ী প্রাসঙ্গিক তথ্য সাজানো",
            "শুধুমাত্র বইয়ের বারকোড প্রিন্ট করা",
            "ইন্টারনেট সংযোগ বন্ধ রাখা",
        ],
        index=None,
        key="u_mcq1",
    )
    u_mcq2 = st.radio(
        "MCQ 2. Digital Library-তে AI Recommendation System কীসের ওপর ভিত্তি"
        " করে ডকুমেন্ট সুপারিশ করে?",
        [
            "শুধু প্রকাশনার সালের ওপর",
            "ব্যবহারকারীর প্রোফাইল, আগ্রহ ও পূর্ববর্তী সার্চ আচরণের ওপর",
            "বইয়ের পৃষ্ঠাসংখ্যার ওপর",
            "লাইব্রেরির কর্মচারীর সংখ্যার ওপর",
        ],
        index=None,
        key="u_mcq2",
    )
    u_mcq3 = st.radio(
        "MCQ 3. Natural Language Processing (NLP) গ্রন্থাগার পরিষেবায় কোন কাজে"
        " ব্যবহৃত হয়?",
        [
            "Automated Summarization এবং Chatbot Reference Service-এ",
            "ভবন নির্মাণে",
            "বিদ্যুৎ বিল পরিশোধে",
            "হার্ডওয়্যার পরিষ্কার করতে",
        ],
        index=None,
        key="u_mcq3",
    )
    u_mcq4 = st.radio(
        "MCQ 4. Information Assimilation বলতে কী বোঝায়?",
        [
            "শুধু পিডিএফ ফাইল সেভ করা",
            "প্রাপ্ত তথ্য সঠিকভাবে বোঝা, স্মৃতিতে ধারণ করা এবং বাস্তব ক্ষেত্রে"
            " প্রয়োগ করা",
            "সার্চ রেজাল্ট এড়িয়ে যাওয়া",
            "কেবল শিরোনাম পড়া",
        ],
        index=None,
        key="u_mcq4",
    )
    u_mcq5 = st.radio(
        "MCQ 5. একজন Beginner ব্যবহারকারীর জন্য কোন ধরনের তথ্য উপস্থাপনা"
        " সর্বাধিক সহায়ক?",
        [
            "জটিল গাণিতিক সমীকরণ",
            "সহজ ভাষার সারসংক্ষেপ (Simplified Summary) ও উদাহরণ",
            "শুধু কাঁচা ডেটাসেট",
            "অপ্রাসঙ্গিক রেফারেন্স তালিকা",
        ],
        index=None,
        key="u_mcq5",
    )

    u_mcq_list = [u_mcq1, u_mcq2, u_mcq3, u_mcq4, u_mcq5]
    u_mcq_score = sum([
        u_mcq1 == "ব্যবহারকারীর জ্ঞান ও প্রয়োজন অনুযায়ী প্রাসঙ্গিক তথ্য সাজানো",
        u_mcq2 == "ব্যবহারকারীর প্রোফাইল, আগ্রহ ও পূর্ববর্তী সার্চ আচরণের ওপর",
        u_mcq3 == "Automated Summarization এবং Chatbot Reference Service-এ",
        u_mcq4
        == "প্রাপ্ত তথ্য সঠিকভাবে বোঝা, স্মৃতিতে ধারণ করা এবং বাস্তব ক্ষেত্রে"
        " প্রয়োগ করা",
        u_mcq5 == "সহজ ভাষার সারসংক্ষেপ (Simplified Summary) ও উদাহরণ",
    ])
    if all(u_mcq_list):
      st.info(f"✅ Understanding MCQ Auto-Score: **{u_mcq_score} / 5**")

    u_sa1 = st.text_input(
        "Short Answer 6: Academic Library-তে AI-এর দুটি প্রধান ব্যবহার লিখুন:",
        key="u_sa1",
    )
    u_sa2 = st.text_input(
        "Short Answer 7: Traditional IR এবং Personalized IR-এর মধ্যে মূল"
        " পার্থক্য কী?",
        key="u_sa2",
    )
    u_sa3 = st.text_input(
        "Short Answer 8: User Modelling কীভাবে Information Overload কমায়?",
        key="u_sa3",
    )
    u_sa4 = st.text_input(
        "Short Answer 9: Automated Summary কীভাবে তথ্য বুঝতে সাহায্য করে?",
        key="u_sa4",
    )

    u_summary_task = st.text_area(
        "Summary Writing Task (Question 10): আপনি যে Document-গুলো পড়েছেন,"
        " তার মূল বক্তব্য নিজের ভাষায় ১০০–১৫০ শব্দের মধ্যে লিখুন:",
        key="u_summary_task",
    )

    u_subjective_score = st.number_input(
        "Evaluator Score for Short Answers & Summary (0–15 Marks)",
        min_value=0.0,
        max_value=15.0,
        value=None,
        placeholder="0 - 15",
        key="u_subj_score",
    )
    total_understanding_20 = u_mcq_score + (u_subjective_score or 0.0)
    understanding_pct = round((total_understanding_20 / 20.0) * 100, 1)

    st.markdown("---")

    st.subheader(
        "1️⃣4️⃣ Immediate Retention Measurement (Document পড়ার পরপরই)"
    )
    imm_q1 = st.text_area(
        "1. AI-এর দুটি প্রধান Library Application লিখুন:",
        key="imm_q1",
        height=70,
    )
    imm_q2 = st.text_area(
        "2. AI-Based Recommendation Service কীভাবে কাজ করে?",
        key="imm_q2",
        height=70,
    )
    imm_q3 = st.text_area(
        "3. Digital Reference Service-এ AI-এর ভূমিকা ব্যাখ্যা করুন:",
        key="imm_q3",
        height=70,
    )
    imm_retention_pct = st.number_input(
        "Immediate Retention Score (% হিসেবে, যেমন: 85)",
        min_value=0.0,
        max_value=100.0,
        value=None,
        placeholder="0 - 100%",
        key="imm_ret_pct",
    )

    st.markdown("---")

    st.subheader(
        "1️⃣5️⃣ Application Measurement (Practical Problem Solving & Rubric)"
    )
    st.warning(
        '📌 **Practical Task:** "আপনার কলেজ লাইব্রেরিতে AI-based Information'
        ' Retrieval System চালু করতে হলে কী কী ব্যবস্থা গ্রহণ করবেন?"'
    )
    application_ans = st.text_area(
        "আপনার বিস্তারিত পরিকল্পনা লিখুন:", key="app_text", height=110
    )

    st.markdown("**Evaluator Rubric Scoring (প্রতিটি প্যারামিটারে ০–৫ নম্বর):**")
    r_c1, r_c2 = st.columns(2)
    with r_c1:
      rub_conceptual = st.number_input(
          "1. Conceptual Understanding (0–5)",
          min_value=0.0,
          max_value=5.0,
          value=None,
          placeholder="0 - 5",
          key="rub_conc",
      )
      rub_problem = st.number_input(
          "3. Problem Solving (0–5)",
          min_value=0.0,
          max_value=5.0,
          value=None,
          placeholder="0 - 5",
          key="rub_prob",
      )
    with r_c2:
      rub_practical = st.number_input(
          "2. Practical Application (0–5)",
          min_value=0.0,
          max_value=5.0,
          value=None,
          placeholder="0 - 5",
          key="rub_prac",
      )
      rub_logical = st.number_input(
          "4. Logical Explanation (0–5)",
          min_value=0.0,
          max_value=5.0,
          value=None,
          placeholder="0 - 5",
          key="rub_logi",
      )

    app_total_20 = (
        (rub_conceptual or 0.0)
        + (rub_practical or 0.0)
        + (rub_problem or 0.0)
        + (rub_logical or 0.0)
    )
    app_score_pct = round((app_total_20 / 20.0) * 100, 1)
    if all(
        x is not None
        for x in [rub_conceptual, rub_practical, rub_problem, rub_logical]
    ):
      st.info(
          f"🎯 **Calculated Application Score:** `{app_total_20} / 20` ="
          f" **`{app_score_pct}%`**"
      )

    st.markdown("---")

    st.subheader(
        "1️⃣6️⃣ User Satisfaction Measurement (Questionnaire – Section D)"
    )
    likert_opts = [
        "1 - Strongly Disagree",
        "2 - Disagree",
        "3 - Neutral",
        "4 - Agree",
        "5 - Strongly Agree",
    ]
    sat_d1 = st.radio(
        "1. Search Results আমার Information Needs-এর সঙ্গে সামঞ্জস্যপূর্ণ ছিল।",
        likert_opts,
        index=None,
        horizontal=True,
        key="sat_d1",
    )
    sat_d2 = st.radio(
        "2. System আমাকে Relevant Information খুঁজতে সাহায্য করেছে।",
        likert_opts,
        index=None,
        horizontal=True,
        key="sat_d2",
    )
    sat_d3 = st.radio(
        "3. Information বুঝতে আমার সুবিধা হয়েছে।",
        likert_opts,
        index=None,
        horizontal=True,
        key="sat_d3",
    )
    sat_d4 = st.radio(
        "4. Search করতে আমার সময় কম লেগেছে।",
        likert_opts,
        index=None,
        horizontal=True,
        key="sat_d4",
    )
    sat_d5 = st.radio(
        "5. Recommended Documents আমার জন্য উপযোগী ছিল।",
        likert_opts,
        index=None,
        horizontal=True,
        key="sat_d5",
    )
    sat_d6 = st.radio(
        "6. System-এর Presentation সহজবোধ্য ছিল।",
        likert_opts,
        index=None,
        horizontal=True,
        key="sat_d6",
    )
    sat_d7 = st.radio(
        "7. আমি ভবিষ্যতে এই System ব্যবহার করতে চাই।",
        likert_opts,
        index=None,
        horizontal=True,
        key="sat_d7",
    )

    sat_d_list = [sat_d1, sat_d2, sat_d3, sat_d4, sat_d5, sat_d6, sat_d7]
    if all(sat_d_list):
      sat_d_scores = [int(s.split(" - ")[0]) for s in sat_d_list]
      sat_mean_score = round(sum(sat_d_scores) / 7, 2)
    else:
      sat_d_scores = [0, 0, 0, 0, 0, 0, 0]
      sat_mean_score = 0.0

    interview_opinion = st.text_area(
        "Qualitative Interview / User Opinion: সিস্টেমটি ব্যবহারের অভিজ্ঞতা ও"
        " পরামর্শ লিখুন:",
        key="int_opinion",
    )

    b1, b2 = st.columns([1, 2])
    with b1:
      if st.button("⬅️ Back to Step 2 (Search)", key="btn_back_step2"):
        st.session_state.current_step = 2
        st.rerun()

    with b2:
      if st.button(
          "✅ Final Submit & Save All Research Data",
          type="primary",
          key="btn_final_submit",
      ):
        if not all(u_mcq_list) or not all(sat_d_list):
          st.error(
              "❌ অনুগ্রহ করে Understanding MCQ-এর ৫টি প্রশ্ন এবং Section"
              " D-এর ৭টি Satisfaction প্রশ্ন পূরণ করুন।"
          )
        else:
          now_submit = datetime.now()
          base_start = (
              st.session_state.task_start_time
              if st.session_state.task_start_time
              else st.session_state.session_start
          )
          total_time_min = round((time.time() - base_start) / 60, 2)
          query_rev_final = (
              "Yes" if len(st.session_state.queries_executed) > 1 else "No"
          )

          master_record = {
              **up,
              "Part5_Assigned_Task": FIXED_TASK_TITLE,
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
              "Part6_13_Understanding_MCQ_Score_5": u_mcq_score,
              "Part6_13_Short_Ans_6": u_sa1,
              "Part6_13_Short_Ans_7": u_sa2,
              "Part6_13_Short_Ans_8": u_sa3,
              "Part6_13_Short_Ans_9": u_sa4,
              "Part6_13_Summary_Writing_10": u_summary_task,
              "Part6_13_Subjective_Score_15": u_subjective_score or 0.0,
              "Part6_13_Total_Understanding_20": total_understanding_20,
              "Part6_13_Understanding_Pct": understanding_pct,
              "Part6_14_Imm_Ret_Q1": imm_q1,
              "Part6_14_Imm_Ret_Q2": imm_q2,
              "Part6_14_Imm_Ret_Q3": imm_q3,
              "Part6_14_Immediate_Retention_Pct": imm_retention_pct or 0.0,
              "Part6_15_Application_Response": application_ans,
              "Part6_15_Rubric_Conceptual_5": rub_conceptual or 0.0,
              "Part6_15_Rubric_Practical_5": rub_practical or 0.0,
              "Part6_15_Rubric_ProblemSolving_5": rub_problem or 0.0,
              "Part6_15_Rubric_Logical_5": rub_logical or 0.0,
              "Part6_15_Application_Total_20": app_total_20,
              "Part6_15_Application_Score_Pct": app_score_pct,
              "Part6_16_Sat_D1_NeedsMatch": sat_d_scores[0],
              "Part6_16_Sat_D2_RelevantInfo": sat_d_scores[1],
              "Part6_16_Sat_D3_EasyUnderstand": sat_d_scores[2],
              "Part6_16_Sat_D4_LessTime": sat_d_scores[3],
              "Part6_16_Sat_D5_UsefulRecs": sat_d_scores[4],
              "Part6_16_Sat_D6_ClearPresentation": sat_d_scores[5],
              "Part6_16_Sat_D7_FutureUse": sat_d_scores[6],
              "Part6_16_Satisfaction_Mean_5": sat_mean_score,
              "Qualitative_Interview_Opinion": interview_opinion,
              "Completed_Timestamp": now_submit.strftime("%Y-%m-%d %H:%M:%S"),
          }
          save_research_data(MASTER_FILE, master_record)
          st.balloons()
          st.success(
              f"🎉 অভিনন্দন! {clean_uid}-এর সম্পূর্ণ গবেষণা ডেটা সফলভাবে"
              " Google Sheets এবং CSV ফাইলে সংরক্ষিত হয়েছে!"
          )

          if st.button("🔄 Start New Participant Session", key="btn_reset_all"):
            for key in list(st.session_state.keys()):
              del st.session_state[key]
            st.rerun()

# ==============================================================================
# TAB 2: PART 6 (১৪) - DELAYED RETENTION TEST & RETENTION RATE (%) CALCULATOR
# ==============================================================================
with tab_retention:
  st.subheader("1️⃣4️⃣ Delayed Retention Measurement (৭ দিন পর পূরণীয়)")
  ret_user_id = st.text_input(
      "Participant User ID (যেমন: U01, USER2)",
      placeholder="U01",
      key="ret_user_id",
  )
  days_gap = st.number_input(
      "মূল পরীক্ষার পর কত দিন অতিবাহিত হয়েছে?", 1, 30, 7, key="ret_days"
  )

  del_q1 = st.text_area(
      "1. গ্রন্থাগারের দৈনন্দিন পরিষেবা উন্নত করতে কৃত্রিম বুদ্ধিমত্তা (AI)"
      " কীভাবে দুটি প্রধান ক্ষেত্রে সহায়তা করে?",
      key="del_q1",
      height=75,
  )
  del_q2 = st.text_area(
      "2. ব্যবহারকারীর পূর্ববর্তী অনুসন্ধান ও আগ্রহ বিশ্লেষণ করে AI-ভিত্তিক"
      " সুপারিশ ব্যবস্থা (Recommendation System) কীভাবে সঠিক ডকুমেন্ট নির্বাচন"
      " করে?",
      key="del_q2",
      height=75,
  )
  del_q3 = st.text_area(
      "3. অনলাইন বা ডিজিটাল রেফারেন্স ডেস্ক পরিচালনায় AI প্রযুক্তির কার্যকরী"
      " ভূমিকা উদাহরণসহ লিখুন:",
      key="del_q3",
      height=75,
  )

  auto_imm_score = None
  if ret_user_id:
    df_m_check = safe_read_csv(MASTER_FILE)
    if not df_m_check.empty and "User_ID" in df_m_check.columns:
      matched_user = df_m_check[
          df_m_check["User_ID"].astype(str).str.upper()
          == ret_user_id.strip().upper()
      ]
      if (
          not matched_user.empty
          and "Part6_14_Immediate_Retention_Pct" in matched_user.columns
      ):
        auto_imm_score = float(
            matched_user.iloc[-1]["Part6_14_Immediate_Retention_Pct"]
        )
        st.info(
            f"🔍 Master Dataset থেকে **{ret_user_id.strip().upper()}**-এর"
            f" Immediate Retention Score পাওয়া গেছে: **`{auto_imm_score}%`**"
        )

  imm_score_input = st.number_input(
      "Immediate Retention Score (%)",
      min_value=0.0,
      max_value=100.0,
      value=auto_imm_score if auto_imm_score is not None else None,
      placeholder="যেমন: 85.0",
      key="ret_imm_input",
  )

  delayed_score_pct = st.number_input(
      "Delayed Retention Score (% হিসেবে, যেমন: 65)",
      min_value=0.0,
      max_value=100.0,
      value=None,
      placeholder="0 - 100%",
      key="ret_del_score",
  )

  if (
      imm_score_input is not None
      and imm_score_input > 0
      and delayed_

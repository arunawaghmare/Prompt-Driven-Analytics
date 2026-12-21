import pandas as pd
import ollama
import time
import os

# ============================================================
# CONFIGURATION
# ============================================================

MODELS = [
    "phi3:mini",
    "llama3.2",
    "mistral",
    "gemma3",
    "qwen2.5"
]

# ============================================================
# DATASET PATHS
# ============================================================

DATASET_PATHS = {
    "Startup Funding":
        "example_dataset/startup_funding.csv",

    "Order Details":
        "example_dataset/Order Details.csv",

    "Job Market India":
        "example_dataset/job_market_india.csv"
}

# ============================================================
# LOAD STARTUP FUNDING DATASET
# ============================================================

startup_df = pd.read_csv(
    DATASET_PATHS["Startup Funding"]
)

startup_df.columns = startup_df.columns.str.strip()

# Clean funding amount

startup_df["Amount Numeric"] = (
    startup_df["Amount in USD"]
    .astype(str)
    .str.replace(",", "", regex=False)
    .str.replace("$", "", regex=False)
    .str.strip()
)

startup_df["Amount Numeric"] = pd.to_numeric(
    startup_df["Amount Numeric"],
    errors="coerce"
)

# Clean date

startup_df["Parsed Date"] = pd.to_datetime(
    startup_df["Date dd/mm/yyyy"],
    dayfirst=True,
    errors="coerce"
)

# ============================================================
# LOAD ORDER DETAILS DATASET
# ============================================================

order_df = pd.read_csv(
    DATASET_PATHS["Order Details"]
)

order_df.columns = order_df.columns.str.strip()

# Numeric columns

order_df["Amount"] = pd.to_numeric(
    order_df["Amount"],
    errors="coerce"
)

order_df["Quantity"] = pd.to_numeric(
    order_df["Quantity"],
    errors="coerce"
)

order_df["Profit"] = pd.to_numeric(
    order_df["Profit"],
    errors="coerce"
)

# ============================================================
# LOAD JOB MARKET DATASET
# ============================================================

job_df = pd.read_csv(
    DATASET_PATHS["Job Market India"]
)

job_df.columns = job_df.columns.str.strip()

job_df["Monthly Salary"] = pd.to_numeric(
    job_df["Monthly Salary"],
    errors="coerce"
)

# ============================================================
# CREATE BENCHMARK QUESTIONS
# ============================================================


def startup_questions(df):

    return [

        {
            "question": "How many startup funding records are there?",
            "expected": str(len(df))
        },

        {
            "question": "How many columns are there?",
            "expected": str(len(df.columns) - 2)
        },

        {
            "question": "What is the first startup name?",
            "expected": str(df.iloc[0]["Startup Name"])
        },

        {
            "question": "What is the last startup name?",
            "expected": str(df.iloc[-1]["Startup Name"])
        },

        {
            "question": "How many unique startup names are there?",
            "expected": str(df["Startup Name"].nunique())
        },

        {
            "question": "What is the most frequent startup name?",
            "expected": str(df["Startup Name"].mode()[0])
        },

        {
            "question": "How many unique industry verticals are there?",
            "expected": str(
                df["Industry Vertical"]
                .dropna()
                .nunique()
            )
        },

        {
            "question": "What is the most frequent industry vertical?",
            "expected": str(
                df["Industry Vertical"]
                .dropna()
                .mode()[0]
            )
        },

        {
            "question": "How many E-commerce records are there?",
            "expected": str(
                (
                    df["Industry Vertical"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    == "e-commerce"
                ).sum()
            )
        },

        {
            "question": "How many FinTech records are there?",
            "expected": str(
                (
                    df["Industry Vertical"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    == "fintech"
                ).sum()
            )
        },

        {
            "question": "How many unique cities are there?",
            "expected": str(
                df["City  Location"]
                .dropna()
                .nunique()
            )
        },

        {
            "question": "What is the most frequent city?",
            "expected": str(
                df["City  Location"]
                .dropna()
                .mode()[0]
            )
        },

        {
            "question": "How many startups are located in Bengaluru?",
            "expected": str(
                (
                    df["City  Location"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    == "bengaluru"
                ).sum()
            )
        },

        {
            "question": "How many startups are located in Mumbai?",
            "expected": str(
                (
                    df["City  Location"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    == "mumbai"
                ).sum()
            )
        },

        {
            "question": "How many startups are located in New Delhi?",
            "expected": str(
                (
                    df["City  Location"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    == "new delhi"
                ).sum()
            )
        },

        {
            "question": "How many unique investment types are there?",
            "expected": str(
                df["InvestmentnType"]
                .dropna()
                .nunique()
            )
        },

        {
            "question": "What is the most frequent investment type?",
            "expected": str(
                df["InvestmentnType"]
                .dropna()
                .mode()[0]
            )
        },

        {
            "question": "How many Seed Round investments are there?",
            "expected": str(
                (
                    df["InvestmentnType"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    == "seed round"
                ).sum()
            )
        },

        {
            "question": "How many unique investors are there?",
            "expected": str(
                df["Investors Name"]
                .dropna()
                .nunique()
            )
        },

        {
            "question": "What is the most frequent investor?",
            "expected": str(
                df["Investors Name"]
                .dropna()
                .mode()[0]
            )
        },

        {
            "question": "How many unique subverticals are there?",
            "expected": str(
                df["SubVertical"]
                .dropna()
                .nunique()
            )
        },

        {
            "question": "What is the most frequent subvertical?",
            "expected": str(
                df["SubVertical"]
                .dropna()
                .mode()[0]
            )
        },

        {
            "question": "What is the total funding amount?",
            "expected": str(
                round(df["Amount Numeric"].sum(), 2)
            )
        },

        {
            "question": "What is the average funding amount?",
            "expected": str(
                round(df["Amount Numeric"].mean(), 2)
            )
        },

        {
            "question": "What is the maximum funding amount?",
            "expected": str(
                df["Amount Numeric"].max()
            )
        },

        {
            "question": "What is the minimum funding amount?",
            "expected": str(
                df["Amount Numeric"].min()
            )
        },

        {
            "question": "How many records have missing funding amounts?",
            "expected": str(
                df["Amount Numeric"].isna().sum()
            )
        },

        {
            "question": "How many records have missing investor names?",
            "expected": str(
                df["Investors Name"].isna().sum()
            )
        },

        {
            "question": "How many records have missing industry verticals?",
            "expected": str(
                df["Industry Vertical"].isna().sum()
            )
        },

        {
            "question": "What is the earliest funding year?",
            "expected": str(
                int(df["Parsed Date"].dt.year.min())
            )
        }
    ]


# ============================================================
# ORDER DETAILS QUESTIONS
# ============================================================


def order_questions(df):

    return [

        {
            "question": "What is the total amount?",
            "expected": str(df["Amount"].sum())
        },

        {
            "question": "What is the average amount?",
            "expected": str(round(df["Amount"].mean(), 2))
        },

        {
            "question": "What is the maximum amount?",
            "expected": str(df["Amount"].max())
        },

        {
            "question": "What is the minimum amount?",
            "expected": str(df["Amount"].min())
        },

        {
            "question": "How many records are there?",
            "expected": str(len(df))
        },

        {
            "question": "What is the total quantity?",
            "expected": str(df["Quantity"].sum())
        },

        {
            "question": "What is the average quantity?",
            "expected": str(round(df["Quantity"].mean(), 2))
        },

        {
            "question": "What is the maximum quantity?",
            "expected": str(df["Quantity"].max())
        },

        {
            "question": "What is the minimum quantity?",
            "expected": str(df["Quantity"].min())
        },

        {
            "question": "How many unique quantities are there?",
            "expected": str(df["Quantity"].nunique())
        },

        {
            "question": "What is the total profit?",
            "expected": str(round(df["Profit"].sum(), 2))
        },

        {
            "question": "What is the average profit?",
            "expected": str(round(df["Profit"].mean(), 2))
        },

        {
            "question": "What is the maximum profit?",
            "expected": str(df["Profit"].max())
        },

        {
            "question": "What is the minimum profit?",
            "expected": str(df["Profit"].min())
        },

        {
            "question": "How many unique profit values are there?",
            "expected": str(df["Profit"].nunique())
        },

        {
            "question": "How many unique categories are there?",
            "expected": str(df["Category"].nunique())
        },

        {
            "question": "What is the most frequent category?",
            "expected": str(df["Category"].mode()[0])
        },

        {
            "question": "How many Furniture records are there?",
            "expected": str(
                (
                    df["Category"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    == "furniture"
                ).sum()
            )
        },

        {
            "question": "How many Electronics records are there?",
            "expected": str(
                (
                    df["Category"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    == "electronics"
                ).sum()
            )
        },

        {
            "question": "How many Clothing records are there?",
            "expected": str(
                (
                    df["Category"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    == "clothing"
                ).sum()
            )
        },

        {
            "question": "How many unique sub-categories are there?",
            "expected": str(
                df["Sub-Category"].nunique()
            )
        },

        {
            "question": "What is the most frequent sub-category?",
            "expected": str(
                df["Sub-Category"].mode()[0]
            )
        },

        {
            "question": "How many columns are there?",
            "expected": str(df.shape[1])
        },

        {
            "question": "How many rows are there?",
            "expected": str(df.shape[0])
        },

        {
            "question": "What is the first order ID?",
            "expected": str(
                df.iloc[0]["Order ID"]
            )
        },

        {
            "question": "What is the last order ID?",
            "expected": str(
                df.iloc[-1]["Order ID"]
            )
        },

        {
            "question": "How many orders have profit greater than 100?",
            "expected": str(
                (df["Profit"] > 100).sum()
            )
        },

        {
            "question": "How many orders have amount greater than 1000?",
            "expected": str(
                (df["Amount"] > 1000).sum()
            )
        },

        {
            "question": "How many orders have quantity greater than 5?",
            "expected": str(
                (df["Quantity"] > 5).sum()
            )
        },

        {
            "question": "How many orders have negative profit?",
            "expected": str(
                (df["Profit"] < 0).sum()
            )
        }
    ]


# ============================================================
# JOB MARKET INDIA QUESTIONS
# ============================================================


def job_questions(df):

    return [

        {
            "question": "How many job records are there?",
            "expected": str(len(df))
        },

        {
            "question": "How many columns are there?",
            "expected": str(df.shape[1])
        },

        {
            "question": "How many unique job titles are there?",
            "expected": str(
                df["Job Title"].nunique()
            )
        },

        {
            "question": "What is the most frequent job title?",
            "expected": str(
                df["Job Title"].mode()[0]
            )
        },

        {
            "question": "How many unique states are there?",
            "expected": str(
                df["State"].nunique()
            )
        },

        {
            "question": "What is the most frequent state?",
            "expected": str(
                df["State"].mode()[0]
            )
        },

        {
            "question": "How many jobs are in Maharashtra?",
            "expected": str(
                (
                    df["State"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    == "maharashtra"
                ).sum()
            )
        },

        {
            "question": "How many jobs are in Karnataka?",
            "expected": str(
                (
                    df["State"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    == "karnataka"
                ).sum()
            )
        },

        {
            "question": "How many jobs are in Delhi?",
            "expected": str(
                (
                    df["State"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    == "delhi"
                ).sum()
            )
        },

        {
            "question": "How many jobs are in Tamil Nadu?",
            "expected": str(
                (
                    df["State"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    == "tamil nadu"
                ).sum()
            )
        },

        {
            "question": "How many unique locations are there?",
            "expected": str(
                df["Location"].nunique()
            )
        },

        {
            "question": "What is the most frequent location?",
            "expected": str(
                df["Location"].mode()[0]
            )
        },

        {
            "question": "How many unique localities are there?",
            "expected": str(
                df["Locality"].nunique()
            )
        },

        {
            "question": "What is the most frequent locality?",
            "expected": str(
                df["Locality"]
                .dropna()
                .mode()[0]
            )
        },

        {
            "question": "What is the average monthly salary?",
            "expected": str(
                round(
                    df["Monthly Salary"].mean(),
                    2
                )
            )
        },

        {
            "question": "What is the maximum monthly salary?",
            "expected": str(
                df["Monthly Salary"].max()
            )
        },

        {
            "question": "What is the minimum monthly salary?",
            "expected": str(
                df["Monthly Salary"].min()
            )
        },

        {
            "question": "What is the total monthly salary?",
            "expected": str(
                round(
                    df["Monthly Salary"].sum(),
                    2
                )
            )
        },

        {
            "question": "How many jobs have monthly salary information?",
            "expected": str(
                df["Monthly Salary"].notna().sum()
            )
        },

        {
            "question": "How many jobs have missing monthly salary?",
            "expected": str(
                df["Monthly Salary"].isna().sum()
            )
        },

        {
            "question": "How many jobs have monthly salary greater than 30000?",
            "expected": str(
                (df["Monthly Salary"] > 30000).sum()
            )
        },

        {
            "question": "How many jobs have monthly salary greater than 50000?",
            "expected": str(
                (df["Monthly Salary"] > 50000).sum()
            )
        },

        {
            "question": "How many jobs have monthly salary greater than 100000?",
            "expected": str(
                (df["Monthly Salary"] > 100000).sum()
            )
        },

        {
            "question": "How many jobs have monthly salary below 30000?",
            "expected": str(
                (df["Monthly Salary"] < 30000).sum()
            )
        },

        {
            "question": "How many jobs have missing locality?",
            "expected": str(
                df["Locality"].isna().sum()
            )
        },

        {
            "question": "How many jobs have missing state?",
            "expected": str(
                df["State"].isna().sum()
            )
        },

        {
            "question": "How many jobs have missing location?",
            "expected": str(
                df["Location"].isna().sum()
            )
        },

        {
            "question": "How many jobs have missing job title?",
            "expected": str(
                df["Job Title"].isna().sum()
            )
        },

        {
            "question": "What is the first job title?",
            "expected": str(
                df.iloc[0]["Job Title"]
            )
        },

        {
            "question": "What is the last job title?",
            "expected": str(
                df.iloc[-1]["Job Title"]
            )
        }
    ]


# ============================================================
# BUILD DATASET BENCHMARKS
# ============================================================

DATASETS = {

    "Startup Funding":
        startup_questions(startup_df),

    "Order Details":
        order_questions(order_df),

    "Job Market India":
        job_questions(job_df)
}


# ============================================================
# VERIFY BENCHMARKS
# ============================================================

print("\n")
print("=" * 70)
print("BENCHMARK VERIFICATION")
print("=" * 70)

for dataset_name, questions in DATASETS.items():

    print(
        f"{dataset_name:<25} : "
        f"{len(questions)} questions"
    )

    if len(questions) != 30:

        print(
            "WARNING: This dataset does not have exactly 30 questions."
        )


# ============================================================
# RESULTS
# ============================================================

all_results = []
summary_results = []


# ============================================================
# MAIN EVALUATION
# ============================================================

for dataset_name, questions in DATASETS.items():

    print("\n")
    print("=" * 70)
    print("DATASET:", dataset_name)
    print("=" * 70)

    for model in MODELS:

        print("\n")
        print("-" * 70)
        print("MODEL:", model)
        print("-" * 70)

        correct = 0
        response_times = []

        for number, test in enumerate(
            questions,
            start=1
        ):

            expected = str(
                test["expected"]
            )

            # =================================================
            # PROMPT
            # =================================================

            prompt = f"""
You are a professional business analyst.

Answer the following question using the provided correct
analytical result.

Question:
{test["question"]}

Correct analytical result:
{expected}

Rules:
1. Do NOT change the result.
2. Do NOT calculate anything.
3. Do NOT invent another value.
4. Keep the answer under 2 lines.
5. Return only one professional sentence.
"""

            start = time.time()

            try:

                response = ollama.chat(
                    model=model,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ]
                )

                response_time = (
                    time.time() - start
                )

                ai_answer = (
                    response["message"]
                    ["content"]
                    .strip()
                )

            except Exception as e:

                response_time = (
                    time.time() - start
                )

                ai_answer = "ERROR"

                print(
                    f"\nOllama Error for "
                    f"{model}: {e}"
                )

            response_times.append(
                response_time
            )

            # =================================================
            # ACCURACY MATCH
            # =================================================

            expected_clean = (
                expected
                .lower()
                .strip()
            )

            answer_clean = (
                ai_answer
                .lower()
                .strip()
            )

            if (
                expected_clean
                in answer_clean
            ):

                result = "Correct"

                correct += 1

            else:

                result = "Incorrect"

            # =================================================
            # SAVE DETAIL
            # =================================================

            all_results.append({

                "Dataset":
                    dataset_name,

                "Model":
                    model,

                "Question No":
                    number,

                "Question":
                    test["question"],

                "Expected":
                    expected,

                "AI Answer":
                    ai_answer,

                "Result":
                    result,

                "Response Time (s)":
                    round(
                        response_time,
                        2
                    )
            })

            # =================================================
            # DISPLAY
            # =================================================

            print(
                f"{number:02d}. "
                f"{result:<10} "
                f"{response_time:.2f}s"
            )

        # =====================================================
        # MODEL + DATASET ACCURACY
        # =====================================================

        total_questions = len(
            questions
        )

        accuracy = (
            correct
            / total_questions
        ) * 100

        if response_times:

            avg_time = (
                sum(response_times)
                / len(response_times)
            )

        else:

            avg_time = 0

        summary_results.append({

            "Dataset":
                dataset_name,

            "Model":
                model,

            "Correct Answers":
                correct,

            "Total Questions":
                total_questions,

            "Accuracy (%)":
                round(
                    accuracy,
                    2
                ),

            "Average Response Time (s)":
                round(
                    avg_time,
                    2
                )
        })

        # =====================================================
        # REPORT
        # =====================================================

        print("\n")
        print("MODEL REPORT")
        print("-" * 50)

        print(
            "Dataset              :",
            dataset_name
        )

        print(
            "Model                :",
            model
        )

        print(
            "Correct Answers      :",
            correct
        )

        print(
            "Total Questions      :",
            total_questions
        )

        print(
            f"Accuracy             : "
            f"{accuracy:.2f}%"
        )

        print(
            f"Average Response Time: "
            f"{avg_time:.2f} seconds"
        )


# ============================================================
# CREATE SUMMARY DATAFRAME
# ============================================================

summary_df = pd.DataFrame(
    summary_results
)


# ============================================================
# CREATE DETAILED DATAFRAME
# ============================================================

details_df = pd.DataFrame(
    all_results
)


# ============================================================
# FINAL MODEL SUMMARY
# ============================================================

model_summary = (
    summary_df
    .groupby("Model")
    .agg(
        Total_Correct=(
            "Correct Answers",
            "sum"
        ),

        Total_Questions=(
            "Total Questions",
            "sum"
        ),

        Average_Response_Time=(
            "Average Response Time (s)",
            "mean"
        )
    )
    .reset_index()
)

model_summary[
    "Overall Accuracy (%)"
] = (
    model_summary["Total_Correct"]
    /
    model_summary["Total_Questions"]
    * 100
)

model_summary[
    "Overall Accuracy (%)"
] = model_summary[
    "Overall Accuracy (%)"
].round(2)

model_summary[
    "Average Response Time (s)"
] = model_summary[
    "Average_Response_Time"
].round(2)

model_summary = model_summary[
    [
        "Model",
        "Total_Correct",
        "Total_Questions",
        "Overall Accuracy (%)",
        "Average Response Time (s)"
    ]
]


# ============================================================
# PRINT DATASET × MODEL TABLE
# ============================================================

print("\n\n")
print("=" * 90)
print("DATASET × MODEL ACCURACY COMPARISON")
print("=" * 90)

comparison_table = summary_df.pivot(
    index="Model",
    columns="Dataset",
    values="Accuracy (%)"
)

print(
    comparison_table.to_string()
)


# ============================================================
# PRINT OVERALL MODEL TABLE
# ============================================================

print("\n\n")
print("=" * 90)
print("OVERALL 5-MODEL COMPARISON")
print("=" * 90)

print(
    model_summary.to_string(
        index=False
    )
)


# ============================================================
# BEST MODEL
# ============================================================

best_model_row = model_summary.loc[
    model_summary[
        "Overall Accuracy (%)"
    ].idxmax()
]

fastest_model_row = model_summary.loc[
    model_summary[
        "Average Response Time (s)"
    ].idxmin()
]


print("\n")
print("=" * 90)
print("FINAL RESULTS")
print("=" * 90)

print(
    f"Highest Accuracy Model : "
    f"{best_model_row['Model']}"
)

print(
    f"Highest Accuracy       : "
    f"{best_model_row['Overall Accuracy (%)']:.2f}%"
)

print(
    f"Fastest Model          : "
    f"{fastest_model_row['Model']}"
)

print(
    f"Fastest Avg. Time      : "
    f"{fastest_model_row['Average Response Time (s)']:.2f} seconds"
)


# ============================================================
# SAVE FILES
# ============================================================

summary_df.to_csv(
    "3_datasets_5_models_summary.csv",
    index=False
)

details_df.to_csv(
    "3_datasets_5_models_detailed_results.csv",
    index=False
)

model_summary.to_csv(
    "5_model_overall_comparison.csv",
    index=False
)

print("\n")
print("=" * 90)
print("FILES GENERATED SUCCESSFULLY")
print("=" * 90)

print(
    "1. 3_datasets_5_models_summary.csv"
)

print(
    "2. 3_datasets_5_models_detailed_results.csv"
)

print(
    "3. 5_model_overall_comparison.csv"
)

print("=" * 90)
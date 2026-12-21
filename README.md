:::writing{variant="document" id="73182"}
# Prompt Driven Analytics for Business Users

## Project Overview

Prompt Driven Analytics for Business Users is a web-based data analytics application developed using Python and Streamlit. It allows business users to analyse CSV datasets by asking questions in simple English instead of writing Python code or SQL queries.

The application uses Pandas for data processing and calculations, while Ollama runs the Gemma 3 language model locally to support natural-language interaction.

## Objectives

- Make data analytics easier for non-technical users.
- Allow users to upload and analyse CSV datasets.
- Answer business questions using natural language.
- Display important business performance indicators (KPIs).
- Generate charts for better understanding of data.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| Pandas | Data processing and calculations |
| Ollama | Runs the local language model |
| Gemma 3 | Natural-language interaction |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |

## Main Features

1. **CSV File Upload:** Upload business datasets in CSV format.
2. **Data Preview:** View dataset records, columns and missing values.
3. **Natural Language Queries:** Ask questions in simple English.
4. **KPI Dashboard:** Calculate total, average, maximum, minimum and count.
5. **Category Filtering:** Filter data based on available categorical columns.
6. **Target Tracking:** Compare selected KPI values against a user-defined target.
7. **Data Visualization:** Generate bar charts, line charts and scatter plots.
8. **Question History:** Review previously asked questions.

## Datasets Used

### 1. E-commerce Dataset
Used for analysing sales, profit, quantity, categories and sub-categories.

### 2. Indian Job Market Dataset
Used for analysing job titles, locations, states and salary information.

### 3. Indian Startup Funding Dataset
Used for analysing startup funding, industries, cities and investment amounts.

## System Workflow

1. User uploads a CSV dataset.
2. Pandas reads and prepares the dataset.
3. The application displays a data preview and summary.
4. User enters a question in natural language.
5. The application identifies the requested operation and relevant columns.
6. Pandas performs the required calculations.
7. Ollama runs Gemma 3 to support language interaction and fallback responses.
8. Streamlit displays the results, KPIs and charts.

## Installation and Execution

### Prerequisites

- Python 3.10 or later
- Ollama
- Gemma 3 model

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Prompt-Driven-Analytics.git
cd Prompt-Driven-Analytics
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Install and run Gemma 3

```bash
ollama pull gemma3
```

Make sure the Ollama service is running.

### Step 4: Run the application

```bash
streamlit run app.py
```

The application will open in your web browser.

## Example Questions

- What is the total sales?
- What is the total profit?
- Which category has the highest sales?
- What is the average salary?
- Which startup received the highest funding?
- Which location has the most job records?
- Show the top 5 categories by profit.

## Advantages

- Easy-to-use interface.
- Reduces the need to write code for basic analytics.
- Supports different CSV business datasets.
- Performs calculations using Pandas.
- Uses a locally running language model.

## Limitations

- Currently designed primarily for CSV datasets.
- Natural-language query support depends on the implemented query patterns and available dataset columns.
- Results depend on the quality and structure of the uploaded data.
- Ollama and the Gemma 3 model must be installed locally.

## Future Enhancements

- More flexible natural-language question understanding.
- Automatic data cleaning and insights.
- PDF and Excel report generation.
- Data forecasting and trend analysis.
- Support for additional file formats.

## Author

**Aruna Vijay Waghmare**  
Master of Computer Applications  
SNDT Women's University  
Mumbai, Maharashtra, India

# Dataset V2 Design

## Goal
Move from a small transaction-level classification dataset to a more scalable and learnable advisory dataset.

## Problems in the current dataset
1. Only 100 rows for 12 target classes
2. Some classes have very low support
3. Target labels mix action, product, and reason in one text field
4. Only transaction-level features are available, with almost no user history context

## Recommended V2 structure

### Core user profile columns
- `User_ID`
- `Age`
- `Occupation`
- `City_Tier`
- `Monthly_Income_INR`
- `Dependents_Count`
- `Risk_Tolerance`
- `Credit_Score_Band`
- `Existing_EMI_INR`
- `Emergency_Fund_Months`

### Transaction-level columns
- `Transaction_ID`
- `Transaction_Date`
- `Category`
- `Amount_INR`
- `Payment_Method`
- `Merchant_Type`
- `Is_Essential_Expense`

### Monthly summary columns
- `Month`
- `Monthly_Total_Spend_INR`
- `Monthly_Total_Savings_INR`
- `Monthly_Savings_Rate_%`
- `Debt_to_Income_Ratio`
- `Expense_to_Income_Ratio`
- `Discretionary_Spend_Ratio`
- `Investment_Contribution_INR`
- `Emergency_Fund_Contribution_INR`

### Label redesign
Instead of one text label, split the target into:
- `Advice_Action` -> Reduce / Increase / Maintain / Build / Start / Prioritize
- `Advice_Product` -> Emergency Fund / SIP / Debt Payoff / Fixed Deposit / Recurring Deposit
- `Advice_Amount_Band` -> Low / Medium / High
- `Advice_Rationale` -> Overspending / Low Savings / Good Discipline / High Debt / Goal Planning

This makes modeling easier and supports multi-output prediction.

## Collection strategy
- Capture at least 500-1000 rows before retraining a multi-class model seriously
- Ensure each target family has enough examples
- Preserve user-level identifiers so grouped evaluation remains possible
- Add monthly historical aggregates per user
- Store consistent target logic from a recommendation policy

## Best modeling strategy for V2
1. Build a financial health score
2. Predict advice action and product separately
3. Generate final sentence with a rule-based templating layer
4. Use explainability to show the top reasons behind each prediction

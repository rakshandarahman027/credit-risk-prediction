# Credit Risk Prediction 💳

This project tries to answer a pretty practical question: if you know 
someone's financial history (their income, how much of their credit 
they're using, whether they've been late on payments before), can you 
predict whether they're likely to default on a loan in the next two 
years?

It's built on a public dataset from Kaggle called "Give Me Some 
Credit," with real (anonymized) financial records for 150,000 people.

## Why this matters

Banks and lenders make this kind of decision constantly. Get it wrong 
in one direction, and you lend money to people who can't pay it back. 
Get it wrong the other way, and you turn away good customers who 
actually deserved credit. So the goal here wasn't just "build a model 
that works," but also to understand where the model gets it right, 
where it struggles, and why.

## What I did

1. **Cleaned the data.** Real data is messy. Some people had missing 
   income values, and a few columns had clearly broken entries (like 
   an age of 0, or a credit utilization ratio in the thousands, which 
   doesn't make sense). I filled in missing values and capped the 
   extreme outliers.

2. **Dealt with imbalance.** Only about 7% of people in the dataset 
   actually defaulted. That's a problem, because a lazy model could 
   just guess "no default" for everyone and still be right 93% of the 
   time, while being completely useless. So I made sure the models 
   paid extra attention to the rarer, riskier group.

3. **Built three models, from simple to more advanced**, and compared 
   how they did:

   - **Logistic Regression** is the simplest option, basically drawing 
     one line to separate "likely to default" from "likely fine." 
     Good starting point, but real financial risk isn't usually that 
     simple.
   - **Random Forest** builds hundreds of small decision trees (think 
     flowcharts of yes/no questions like "is their debt ratio high? 
     is their income low?") and lets them vote on the answer together.
   - **XGBoost** also uses lots of small decision trees, but each new 
     tree specifically tries to fix the mistakes the earlier trees 
     made, which usually makes it a bit sharper than Random Forest.

4. **Tried engineering new features** — like combining all the 
   "late payment" columns into one overall lateness score, and a 
   debt-per-credit-line ratio. This didn't meaningfully improve the 
   model, which itself was a useful finding: the original columns 
   already captured most of that signal.

5. **Used SHAP to explain the model's decisions.** A model that just 
   spits out "risky" or "not risky" isn't very trustworthy on its own. 
   SHAP shows which specific factors pushed a prediction one way or 
   the other, which turns a black box into something you can actually 
   reason about.

## How the models did

| Model | ROC-AUC | Precision (catching real defaulters correctly) | Recall (catching how many defaulters overall) |
|---|---|---|---|
| Logistic Regression | 0.857 | 0.22 | 0.75 |
| Random Forest | 0.836 | 0.53 | 0.15 |
| XGBoost | 0.853 | 0.23 | 0.71 |

A quick note on what precision and recall actually mean here: 
precision asks "when the model says someone will default, how often 
is it actually right?" and recall asks "out of everyone who really 
did default, how many did the model manage to catch?" There's usually 
a tradeoff between the two, and you can see it clearly above. Random 
Forest became very cautious and precise but missed most actual 
defaulters, while Logistic Regression and XGBoost caught more 
defaulters but with more false alarms along the way. XGBoost ended up 
being the best overall balance.

Here's the confusion matrix for the XGBoost model, which shows this 
same tradeoff visually — out of 2,005 people who actually defaulted, 
it correctly caught 1,419 of them, while flagging 4,675 safe borrowers 
as risky along the way:

![Confusion Matrix](confusion_matrix.png)

## What SHAP revealed

Turns out the model's reasoning lines up with common sense. The two 
biggest drivers of predicted risk were how much of their available 
credit someone was using, and how often they'd been late on payments 
before. Both of those matching real-world intuition was a good sign 
that the model actually learned something meaningful, rather than 
picking up on noise.

## Tools used

Python, pandas, scikit-learn, XGBoost, SHAP

## Data source

[Give Me Some Credit (Kaggle)](https://www.kaggle.com/c/GiveMeSomeCredit)

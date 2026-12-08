
"""
The objective of this script is to analize the titanic dataset.
"""

import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt

# Data load
os.chdir("./Documentos/datasets/titanic")

train_ds = pd.read_csv("train.csv")
train_ds.shape
# The dataset has 891 rows and 12 columns. Let's start doing an exploratory 
# data analysis of the columns.
train_ds.columns.values

# Column 1: PassengerId
train_ds["PassengerId"].values[0:10]
type(train_ds["PassengerId"].values[0])
sum(train_ds["PassengerId"].isnull())
# The column does not contain null values.
len(train_ds["PassengerId"].unique())
# So the column contains a unique id for each observation.
[train_ds["PassengerId"].min(), train_ds["PassengerId"].max()]
# Are the ids ordered?
sum(train_ds["PassengerId"].sort_values() == train_ds["PassengerId"])
# Ans: yes
# So, this variable only identifies each observation and will not be usefull
# for prediction purposes.

# Column 2: Survived
train_ds["Survived"].head()
train_ds["Survived"].unique()
sum(train_ds["Survived"].isnull())
# It consist of two values, 0 if the passanger didn't survived and 1 if he did it.
# This will be the variable that we want to predict.
counts = train_ds["Survived"].value_counts()
survived = counts.index
percentage = list(map(lambda x : str(x) + "%", round(100*counts/sum(counts), 2).values))
# counts_frame = pd.DataFrame({"survived" : survived, "counts" : counts.values, 
#                              "percentage" : percentage})

counts_frame = pd.DataFrame({"survived" : list(map(lambda x : str(x), survived)), 
                             "counts" : counts.values, "percentage" : percentage})

print(counts_frame)
print(counts_frame.to_string(index = False))

plt.bar(counts_frame["survived"], counts_frame["counts"], color = "seagreen")
plt.title("Survived frequencies")

# Trying to add labels to the bars
fig, ax = plt.subplots()
bar_container = ax.bar(counts_frame["survived"], counts_frame["counts"])
ax.set(ylabel='speed in MPH', title='Running speeds')
ax.bar_label(bar_container, fmt='{:,.0f}')
# Another try...
fig, ax = plt.subplots()
bar_container = ax.bar(counts_frame["survived"], counts_frame["counts"])
ax.set(ylabel='speed in MPH', title='Running speeds')
ax.set_yticks(counts_frame["counts"], labels = counts_frame["percentage"])
# Third try...
fruit_names = ['Coffee', 'Salted Caramel', 'Pistachio']
fruit_counts = [4000, 2000, 7000]

fig, ax = plt.subplots()
bar_container = ax.bar(counts_frame["survived"], counts_frame["counts"])
ax.set(ylabel='pints sold', title='Gelato sales by flavor')
ax.bar_label(bar_container, fmt='{:,.0f}')

f = lambda x: f'{x :.2f}%'
f(61.62)

# Let's do again the counts_frame dataframe
percentage = round(100*counts/sum(counts), 2).values
counts_frame = pd.DataFrame({"survived" : list(map(lambda x : str(x), survived)), 
                             "counts" : counts.values, "percentage" : percentage})

# Another try...
plt.bar(counts_frame["survived"], counts_frame["counts"])
plt.text(0, counts_frame["counts"][0] - 200, 
         counts_frame["percentage"][0])


# Testing a new code...
# Function to add value labels on top of bars
def add_labels(x, y):
    for i in range(len(x)):
        plt.text(i, y[i] - 1000, y[i])  # Placing text slightly above the bar

# Data for the bar chart
x = ["Engineering", "BSc", "MBA", "Bcom", "BBA", "MSc"]
y = [9330, 4050, 3030, 5500, 8040, 4560]

# Creating bar chart
plt.bar(x, y)

# Adding value labels
add_labels(x, y)

# Adding title and labels
plt.title("College Admission")
plt.xlabel("Courses")
plt.ylabel("Number of Admissions")

# Display the chart
plt.show()

# Another try...
plt.bar(counts_frame["survived"], counts_frame["counts"], color = "seagreen")
plt.text(0, counts_frame["counts"][0] - 340, 
         counts_frame["percentage"][0], ha = "center")
plt.text(1, counts_frame["counts"][1] - 150, 
         counts_frame["percentage"][1], ha = "center")
plt.title("Survived frequencies")

# Using half of the height
plt.bar(counts_frame["survived"], counts_frame["counts"], color = "seagreen")
plt.text(0, counts_frame["counts"][0]//2, 
         counts_frame["percentage"][0], ha = "center", color = "white")
plt.text(1, counts_frame["counts"][1]//2, 
         counts_frame["percentage"][1], ha = "center", color = "white")
plt.title("Survived frequencies")

# Column 3: Pclass
train_ds["Pclass"].head()
train_ds["Pclass"].unique()
sum(train_ds["Pclass"].isnull())

counts = train_ds["Pclass"].value_counts()
classes = counts.index
percentage = list(map(lambda x : str(x) + "%", round(100*counts/sum(counts), 2).values))
# counts_frame = pd.DataFrame({"survived" : survived, "counts" : counts.values, 
#                              "percentage" : percentage})

counts_frame = pd.DataFrame({"class" : list(map(lambda x : str(x), classes)), 
                             "counts" : counts.values, "percentage" : percentage})


plt.bar(counts_frame["class"], counts_frame["counts"], color = "teal")
plt.text(0, counts_frame["counts"][0]//2, 
         counts_frame["percentage"][0], ha = "center", color = "white")
plt.text(1, counts_frame["counts"][1]//2, 
         counts_frame["percentage"][1], ha = "center", color = "white")
plt.text(2, counts_frame["counts"][2]//2, 
         counts_frame["percentage"][2], ha = "center", color = "white")
plt.title("Class frequencies")

# Percentage of survived for each class
train_ds[train_ds["Pclass"] == 3]["Survived"].value_counts()
train_ds[train_ds["Pclass"] == 1]["Survived"].value_counts()
train_ds[train_ds["Pclass"] == 2]["Survived"].value_counts()

# counts_frame["not_survived"] = pd.Series(np.array([0]*3))
# counts_frame["survived"] = pd.Series(np.array([0]*3))
counts_frame.loc[0, ["not_survived", "survived"]] = train_ds[train_ds["Pclass"] == 3]["Survived"].value_counts().values
counts_frame.loc[1, ["not_survived", "survived"]] = train_ds[train_ds["Pclass"] == 1]["Survived"].value_counts().values
counts_frame.loc[2, ["not_survived", "survived"]] = train_ds[train_ds["Pclass"] == 2]["Survived"].value_counts().values

test = [372, 119]
test = np.array(test)
test = (100*test/sum(test)).round(2)
f = lambda x : list(map(str, x))
ff = lambda x : list(map(lambda y : y + "%", x))
ff(f(test))

(counts_frame.loc[0, ["not_survived", "survived"]]/sum(counts_frame.loc[0, ["not_survived", "survived"]])).values
test = (counts_frame.loc[0, ["not_survived", "survived"]]/sum(counts_frame.loc[0, ["not_survived", "survived"]])).values
for i in range(0, len(test)):
    print(i)

# How to add new columns to an existing dataframe...
counts_frame.assign(new = np.random.rand(3))

new_columns = []
for i in range(0, 3):
    aux = (counts_frame.loc[i, ["not_survived", "survived"]]/sum(counts_frame.loc[i, ["not_survived", "survived"]])).values
    aux = np.array(list(100*aux)).round(2)
    aux = ff(f(aux))
    new_columns.append(aux)


counts_frame = counts_frame.assign(percentage_not = [""]*3, percentage_yes = [""]*3)
for i in range(0, 3):
    aux = (counts_frame.loc[i, ["not_survived", "survived"]]/sum(counts_frame.loc[i, ["not_survived", "survived"]])).values
    aux = np.array(list(100*aux)).round(2)
    aux = ff(f(aux))
    counts_frame.loc[i, ["percentage_not", "percentage_yes"]] = aux


plt.bar(["0", "1"], counts_frame[counts_frame["class"] == "3"][["not_survived", "survived"]], color = "teal")
# This does not work, so let's try with "subframes"
#
# First test...
test = counts_frame[counts_frame["class"] == "3"][["not_survived", "survived"]]
subframe = pd.DataFrame({"survived" : ["0", "1"], "counts" : test.values[0]})
plt.bar(subframe["survived"], subframe["counts"])

# Now with a loop...
for i in counts_frame["class"]:
    counts = counts_frame[counts_frame["class"] == i][["not_survived", "survived"]]
    subframe = pd.DataFrame({"survived" : ["0", "1"], "counts" : counts.values[0]})
    plt.bar(subframe["survived"], subframe["counts"])

# Let's try to make the plots separated
# Class 3
counts = counts_frame[counts_frame["class"] == "3"][["not_survived", "survived"]]
percentages = counts_frame[counts_frame["class"] == "3"][["percentage_not", "percentage_yes"]]
subframe = pd.DataFrame({"survived" : ["0", "1"], "counts" : counts.values[0], "percentage" : percentages.values[0]})
plt.bar(subframe["survived"], subframe["counts"], color = "darkslategray")
plt.text(0, subframe["counts"][0]//2, 
         subframe["percentage"][0], ha = "center", color = "white")
plt.text(1, subframe["counts"][1]//2, 
         subframe["percentage"][1], ha = "center", color = "white")
plt.title("Survived  class 3")
# Class 2
counts = counts_frame[counts_frame["class"] == "2"][["not_survived", "survived"]]
percentages = counts_frame[counts_frame["class"] == "2"][["percentage_not", "percentage_yes"]]
subframe = pd.DataFrame({"survived" : ["0", "1"], "counts" : counts.values[0], "percentage" : percentages.values[0]})
plt.bar(subframe["survived"], subframe["counts"], color = "teal")
plt.text(0, subframe["counts"][0]//2, 
         subframe["percentage"][0], ha = "center", color = "white")
plt.text(1, subframe["counts"][1]//2, 
         subframe["percentage"][1], ha = "center", color = "white")
plt.title("Survived  class 2")
# Class 1
counts = counts_frame[counts_frame["class"] == "1"][["not_survived", "survived"]]
percentages = counts_frame[counts_frame["class"] == "1"][["percentage_not", "percentage_yes"]]
subframe = pd.DataFrame({"survived" : ["0", "1"], "counts" : counts.values[0], "percentage" : percentages.values[0]})
plt.bar(subframe["survived"], subframe["counts"], color = "darkturquoise")
plt.text(0, subframe["counts"][0]//2, 
         subframe["percentage"][0], ha = "center", color = "white")
plt.text(1, subframe["counts"][1]//2, 
         subframe["percentage"][1], ha = "center", color = "white")
plt.title("Survived  class 1")

# Grouped plots
classes = [3]*2
classes.extend([1]*2)
classes.extend([2]*2)
survived = list(counts_frame[counts_frame["class"] == "3"][["not_survived", "survived"]].values[0])
percentage = list(counts_frame[counts_frame["class"] == "3"][["percentage_not", "percentage_yes"]].values[0])
for i in ["1", "2"]:
    survived.extend(list(counts_frame[counts_frame["class"] == i][["not_survived", "survived"]].values[0]))
    percentage.extend(list(counts_frame[counts_frame["class"] == i][["percentage_not", "percentage_yes"]].values[0]))



counts_frame_long = pd.DataFrame({"class" : classes, "survived" : [0, 1]*3, 
                                  "counts" : survived, "percentage" : percentage})


counts_frame[["class", "not_survived", "survived"]].pivot_table(index = "class").plot.barh(title = "Survived for each class", xlabel = "counts", color = ["darkslategray", "darkcyan"])


# Column 4: Name

train_ds["Name"].head()
len(train_ds["Name"].unique())
# The variable contains the names of the passengers.
# No name is repeated.
# How many repeated surnames in the variable?
surnames = []
for i in range(0, train_ds.shape[0]):
    surnames.append(train_ds["Name"][i].split()[0].split(',')[0])

surnames = pd.Series(surnames)
len(surnames.unique())
# Only 661 surnames are unique, so some of them are repeated.
# Let's create a dataframe with two columns, one with the passenger id and other
# with the passenger surname.
repeated_df = pd.DataFrame({"PassengerId" : train_ds["PassengerId"], "surname" : surnames})

repeated = []
for i in repeated_df["surname"]:
    repeated.append(list(repeated_df[repeated_df["surname"] == i].index.values))


repeated_df = repeated_df.assign(repeated = repeated)
len_rep = []
more_than_one = []
for i in range(0, repeated_df.shape[0]):
    more_than_one.append(len(repeated_df["repeated"][i]) > 1)
    len_rep.append(len(repeated_df["repeated"][i]))

repeated_df = repeated_df.assign(len_rep = len_rep, more_than_one = more_than_one)

# Let's inspect the first repeated surnames
train_ds.loc[repeated_df["repeated"][0]][["Name", "Pclass"]]
# It seems that in this case the passengers are brothers or maye father and son.
train_ds.loc[repeated_df["repeated"][0]][["Name", "Pclass", "Age"]]
# Inspecting also their ages, we can reject the father and son hypothesis.
# Let's test another
train_ds.loc[repeated_df["repeated"][3]][["Name", "Pclass", "Age"]]
# Here the case is clearly of a married couple.
# Let's inspect the surname with more appearances
np.sort(repeated_df["len_rep"].unique())
# The surname with more appearaces has up to nine.
repeated_df[repeated_df["len_rep"] == 9]["surname"]
train_ds.iloc[repeated_df.loc[13]["repeated"]][["Name", "Pclass", "Age"]]
# We could thought that all are members of a same family, maybe husband, wife, 
# their children and a husband's brother.

# Column 5: Sex

train_ds["Sex"].head()
len(train_ds["Sex"].unique())
sum(train_ds["Sex"].isnull())

train_ds["Sex"].value_counts()
train_ds["Sex"].value_counts().plot.bar()
percentages = train_ds["Sex"].value_counts()/sum(train_ds["Sex"].value_counts())
percentages = round(100*percentages, 2)
percentages = list(map(lambda x : str(x) + "%", percentages))

counts = train_ds["Sex"].value_counts()
plt.bar(counts.index, counts.values, color = "powderblue")
plt.text(0, counts[0]//2, 
         percentages[0], ha = "center", color = "black")
plt.text(1, counts[1]//2, 
         percentages[1], ha = "center", color = "black")
plt.title("Passengers by sex")
# There were almost twice as many men as women among the passengers.
#
# Now let's check the quantity of survivors for both sexes.
# After that, let's see the same for each of the classes.
survived = [train_ds[train_ds["Sex"] == "male"]["Survived"].value_counts()[1]]
survived.extend([train_ds[train_ds["Sex"] == "female"]["Survived"].value_counts()[0]])
not_survived = [train_ds[train_ds["Sex"] == "male"]["Survived"].value_counts()[0]]
not_survived.extend([train_ds[train_ds["Sex"] == "female"]["Survived"].value_counts()[1]])
# Create a grouped barplot with this data.
counts_frame = pd.DataFrame({"sex" : ["male", "female"], "survived" : survived, 
                             "not_survived" : not_survived})

counts_frame.pivot_table(index = "sex").plot.barh(color = ["darkolivegreen", "greenyellow"], xlabel = "counts", title = "Survivors for each sex")
# Note: add percentages to this dataframe
percentage_yes = [round(100*counts_frame["survived"][0]/sum(counts_frame.loc[0][["survived", "not_survived"]]), 2)]
percentage_yes.extend([round(100*counts_frame["survived"][1]/sum(counts_frame.loc[1][["survived", "not_survived"]]), 2)])
percentage_no = [round(100*counts_frame["not_survived"][0]/sum(counts_frame.loc[0][["survived", "not_survived"]]), 2)]
percentage_no.extend([round(100*counts_frame["not_survived"][1]/sum(counts_frame.loc[1][["survived", "not_survived"]]), 2)])
percentage_yes = list(map(lambda x : str(x) + "%", percentage_yes))
percentage_no = list(map(lambda x : str(x) + "%", percentage_no))
counts_frame = counts_frame.assign(percentage_yes = percentage_yes)
counts_frame = counts_frame.assign(percentage_no = percentage_no)

# Let's observe the survivors by sex and class.

classes = []
for i in range(1, 4):
    classes.extend([i]*4)
    
    

# rows = (train_ds["Pclass"] == 1) and (train_ds["Sex"] == "male")
# survived = train_ds[([train_ds["Pclass"] == 1] and [train_ds["Sex"] == "male"])[0]][["Survived", "Sex", "Pclass"]]
# survived = train_ds[([train_ds["Pclass"] == 1] and [train_ds["Sex"] == "male"])[0]][["Survived", "Sex", "Pclass"]]
sex = ["male"]*2
sex.extend(["female"]*2)
cs_frame = pd.DataFrame({"class" : classes, "sex" : sex*3, "survived" : [0, 1]*6})
# Note: when the dataframe is completed, add a column with values male1, female1, 
# male2, female2 ... It will substitute the values of the column sex in the 
# previous dataframe.

# Male, class 1
condition1 = train_ds["Pclass"] == 1
condition2 = train_ds["Sex"] == "male"
condition1 = [condition1]
condition2 = [condition2]
# test1 = (condition1 and condition2)[0]
selection = []
for i in range(0, len(condition1[0])):
    selection.append(condition1[0][i] and condition2[0][i])
    

counts = list(train_ds.loc[selection][["Sex", "Pclass", "Survived"]].value_counts().values)

# Female, class 1
condition1 = train_ds["Pclass"] == 1
condition2 = train_ds["Sex"] == "female"
condition1 = [condition1]
condition2 = [condition2]
selection = []
for i in range(0, len(condition1[0])):
    selection.append(condition1[0][i] and condition2[0][i])
    

counts.extend(list(train_ds.loc[selection][["Sex", "Pclass", "Survived"]].value_counts().sort_values().values))

# Male, class 2
condition1 = train_ds["Pclass"] == 2
condition2 = train_ds["Sex"] == "male"
condition1 = [condition1]
condition2 = [condition2]
selection = []
for i in range(0, len(condition1[0])):
    selection.append(condition1[0][i] and condition2[0][i])
    

counts.extend(list(train_ds.loc[selection][["Sex", "Pclass", "Survived"]].value_counts().values))

# Female, class 2
condition1 = train_ds["Pclass"] == 2
condition2 = train_ds["Sex"] == "female"
condition1 = [condition1]
condition2 = [condition2]
selection = []
for i in range(0, len(condition1[0])):
    selection.append(condition1[0][i] and condition2[0][i])
    

counts.extend(list(train_ds.loc[selection][["Sex", "Pclass", "Survived"]].value_counts().sort_values().values))

# Male, class 3
condition1 = train_ds["Pclass"] == 3
condition2 = train_ds["Sex"] == "male"
condition1 = [condition1]
condition2 = [condition2]
selection = []
for i in range(0, len(condition1[0])):
    selection.append(condition1[0][i] and condition2[0][i])
    

counts.extend(list(train_ds.loc[selection][["Sex", "Pclass", "Survived"]].value_counts().values))

# Female, class 3
condition1 = train_ds["Pclass"] == 3
condition2 = train_ds["Sex"] == "female"
condition1 = [condition1]
condition2 = [condition2]
selection = []
for i in range(0, len(condition1[0])):
    selection.append(condition1[0][i] and condition2[0][i])
    

counts.extend(list(train_ds.loc[selection][["Sex", "Pclass", "Survived"]].value_counts().values))

cs_frame = cs_frame.assign(counts = counts)

# Adding a new column that sintetizes the information about the sex and the class
sexclass = []
for i in range(0, cs_frame.shape[0]):
    sexclass.append(cs_frame.iloc[i]["sex"] + str(cs_frame.iloc[i]["class"]))

cs_frame = cs_frame.assign(sexclass = sexclass)

# Note: try to pivot table by not selecting the sex column and by changing sur-
# vived by an str version of itself.
# First let's try to convert survived column to string, if this doesn't works,
# let's try again with a new sexclass column with the form 1male0 for a male
# of the class 1 that survived the crash.
survived2 = list(map(lambda x : str(x), cs_frame["survived"].values))
cs_frame = cs_frame.assign(survived2 = survived2)
cs_frame[["counts", "survived2", "sexclass"]].pivot_table(index = "sexclass")

# This didn't worked, let's continue with option two
ssclass = []
for i in range(0, cs_frame.shape[0]):
    ssclass.append(str(cs_frame.iloc[i]["class"]) + cs_frame.iloc[i]["sex"] + str(cs_frame.iloc[i]["survived"]))


cs_frame = cs_frame.assign(ssclass = ssclass)
cs_frame[["ssclass", "counts"]].pivot_table(index = "ssclass").plot.barh(color = ["darkgreen", "green", "springgreen", "mediumspringgreen", "navy", "darkblue", "aquamarine", "turquoise", "brown", "firebrick", "coral", "orangered"])

# Grouped plot example attempt.
###############################################################################
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.DataFrame()
df['Datetime'] = pd.date_range(start = '01/07/2018', end = '13/08/2021', freq = '15min')
df['Quantity'] = np.random.rand(len(df))
df['month'] = df['Datetime'].dt.month
df['year'] = df['Datetime'].dt.year

df = df.groupby(by = ['month', 'year'])['Quantity'].sum().reset_index()


fig, ax = plt.subplots()

sns.barplot(ax = ax, data = df, x = 'month', y = 'Quantity', hue = 'year')

plt.show()
###############################################################################

class2 = list(map(lambda x : str(x), cs_frame["class"]))
cs_frame = cs_frame.assign(class2 = class2)

fig, ax = plt.subplots()

sns.barplot(ax = ax, data = cs_frame, x = 'class2', y = 'counts', hue = 'sex')

plt.show()


# Column 6: Age

train_ds["Age"].head()
[train_ds["Age"].min(), train_ds["Age"].max()]
sum(train_ds["Age"].isnull())
train_ds["Age"].value_counts(dropna = False)
# How many observations take a value less than 1?
train_ds[train_ds["Age"] < 1]["Age"]

# Plot histogram of the age, histogram of the age for the survivors and a 
# histogram of the age for the passengers that not survived.

plt.hist(train_ds["Age"], bins = 30, color = 'mediumseagreen', edgecolor = "darkgreen")
plt.title("Passenger's age")
plt.xlabel("age")
plt.ylabel("Frequency")
train_ds["Age"].median()
train_ds["Age"].describe()
print("min: ", train_ds["Age"].min(), 
      "\n25th percentile: ", train_ds["Age"].quantile(0.25), 
      "\nmedian: ", train_ds["Age"].median(), 
      "\n75th percentile: ", train_ds["Age"].quantile(0.75), 
      "\n90th percentile: ", train_ds["Age"].quantile(0.90),
      "\n95th percentile: ", train_ds["Age"].quantile(0.95),
      "\n99th percentile: ", train_ds["Age"].quantile(0.99),
      "\nmax: ", train_ds["Age"].max())


train_ds.hist("Age", by = "Survived")
# Changing from 0, 1 to survived, not_survived
plot_frame = train_ds[["Age", "Survived"]]
plot_frame = plot_frame.assign(Survived2 = list(map(lambda x : "survived" if x == 1 else "not survived", train_ds["Survived"])))
plot_frame.hist("Age", by = "Survived2", xrot = 0, color = "steelblue", edgecolor = "black")

selection1 = train_ds["Survived"] == 1
selection0 = train_ds["Survived"] == 0
print("Not survived\n",
      "min: ", train_ds[selection0]["Age"].min(), 
      "\n25th percentile: ", train_ds[selection0]["Age"].quantile(0.25), 
      "\nmedian: ", train_ds[selection0]["Age"].median(), 
      "\n75th percentile: ", train_ds[selection0]["Age"].quantile(0.75), 
      "\n90th percentile: ", train_ds[selection0]["Age"].quantile(0.90),
      "\n95th percentile: ", train_ds[selection0]["Age"].quantile(0.95),
      "\n99th percentile: ", train_ds[selection0]["Age"].quantile(0.99),
      "\nmax: ", train_ds[selection0]["Age"].max())

print("Survived\n",
      "min: ", train_ds[selection1]["Age"].min(), 
      "\n25th percentile: ", train_ds[selection1]["Age"].quantile(0.25), 
      "\nmedian: ", train_ds[selection1]["Age"].median(), 
      "\n75th percentile: ", train_ds[selection1]["Age"].quantile(0.75), 
      "\n90th percentile: ", train_ds[selection1]["Age"].quantile(0.90),
      "\n95th percentile: ", train_ds[selection1]["Age"].quantile(0.95),
      "\n99th percentile: ", train_ds[selection1]["Age"].quantile(0.99),
      "\nmax: ", train_ds[selection1]["Age"].max())


train_ds.boxplot(by ='Survived', column =['Age'], grid = False)


# Column 7: SibSp

train_ds["SibSp"].head()
len(train_ds["SibSp"].unique())
train_ds["SibSp"].unique()
sum(train_ds["SibSp"].isnull())

# The variable accounts for the number of siblings and/or spouses aboard the Titanic 	

# How many passengers had no siblings or spouses onboard?
# Did the passengers with one or more sibling or spouse onboard survived more than
# the ones without them.

sum(train_ds["SibSp"] == 0)
train_ds.shape[0] - sum(train_ds["SibSp"] == 0)
# 608 passengers with no siblings or spouses in the boat and 283 with them.
#
# Survived with no siblings/spouses vs. survived with them.
sibsp_frame = train_ds[["SibSp", "Survived"]]
sibsp_frame = sibsp_frame.assign(zerosiblings = list(map(lambda x : 1 if x == 0 else 0, sibsp_frame["SibSp"])))
sibsp_frame[sibsp_frame["zerosiblings"] == 1]["Survived"].value_counts()
# col1values = [0]*2
# col1values.extend([1]*2)
# plot_frame = pd.DataFrame({"zerosiblings" : col1values, "survived" : [0, 1]*2})
# counts = list(sibsp_frame[sibsp_frame["zerosiblings"] == 1]["Survived"].value_counts().values)
# counts.extend(list(sibsp_frame[sibsp_frame["zerosiblings"] == 0]["Survived"].value_counts().values))
# plot_frame = plot_frame.assign(counts = counts)

# # Let's change zerosiblings and survived to str
# plot_frame = plot_frame.assign(zerosiblings2 = list(map(lambda x : str(x), plot_frame["zerosiblings"])))
# plot_frame = plot_frame.assign(survived2 = list(map(lambda x : str(x), plot_frame["survived"])))

# # Now let's create a new variable that sintetizes the information of zerosiblings2
# # and survived2
# zerosur = list(plot_frame["zerosiblings2"] + plot_frame["survived2"].values)
# plot_frame = plot_frame.assign(zerosur = zerosur)
# plot_frame[["zerosur", "counts"]].pivot_table(index = "zerosur").plot.barh()


# plot_frame = pd.DataFrame({"zerosiblings" : [0, 1], "not_survived" : [398, 151], 
#                            "survived" : []})

survived = [sibsp_frame[sibsp_frame["zerosiblings"] == 1]["Survived"].value_counts()[1]]
survived.extend([sibsp_frame[sibsp_frame["zerosiblings"] == 0]["Survived"].value_counts()[1]])
not_survived = [sibsp_frame[sibsp_frame["zerosiblings"] == 1]["Survived"].value_counts()[0]]
not_survived.extend([sibsp_frame[sibsp_frame["zerosiblings"] == 0]["Survived"].value_counts()[0]])
plot_frame = pd.DataFrame({"SibSp" : ["Zero", "One or more"], 
                           "not_survived" : not_survived, 
                           "survived" : survived})

plot_frame[["SibSp", "not_survived", "survived"]].pivot_table(index = "SibSp").plot.barh(color = ["darkslategray", "darkcyan"], title = "Survived, zero vs. one or more siblings/spouses in the boat.", xlabel = "counts")

# Note: add the columns percentage_not and percentage_yes
percentage_yes = [100*plot_frame.iloc[0][["not_survived", "survived"]][1]/sum(plot_frame.iloc[0][["not_survived", "survived"]])]
percentage_yes.extend([100*plot_frame.iloc[1][["not_survived", "survived"]][1]/sum(plot_frame.iloc[1][["not_survived", "survived"]])])
percentage_yes = list(map(lambda x : round(x, ndigits = 2), percentage_yes))
# percentage_yes = np.round(np.array(list(percentage_yes)), 2)
percentage_yes = list(map(lambda x : str(x) + "%", percentage_yes))

percentage_not = [100*plot_frame.iloc[0][["not_survived", "survived"]][0]/sum(plot_frame.iloc[0][["not_survived", "survived"]])]
percentage_not.extend([100*plot_frame.iloc[1][["not_survived", "survived"]][0]/sum(plot_frame.iloc[1][["not_survived", "survived"]])])
percentage_not = list(map(lambda x : round(x, ndigits = 2), percentage_not))
percentage_not = list(map(lambda x : str(x) + "%", percentage_not))
plot_frame = plot_frame.assign(percentage_not = percentage_not)
plot_frame = plot_frame.assign(percentage_yes = percentage_yes)

round(100*(65.46-53.36)/53.36, 2)
# The number of non survivors is a 22.68% higher among the passengers with zero
# siblings or spouses on the boat.

# Column 8: Parch

train_ds["Parch"].head()
len(train_ds["Parch"].unique())
train_ds["Parch"].unique()
sum(train_ds["Parch"].isnull())

# The variable accounts for the number of parents and/or children of the 
# passenger on the boat.
# It take values from 0 to 6, and has no missing values.

train_ds["Parch"].value_counts()
# The majority of passengers have no children nor parents aboard the boat.

# There were more survivors among the passengers with no parents and/or children
# on the boat or there were more about the ones that have them?

parch_frame = train_ds[["Survived", "Parch"]]
parch_frame = parch_frame.assign(zeroparch = list(map(lambda x : 1 if x == 0 else 0, parch_frame["Parch"])))
# Checking the new variable
parch_frame[parch_frame["zeroparch"] == 1]["Parch"].value_counts()
parch_frame[parch_frame["zeroparch"] == 0]["Parch"].value_counts()
# Variable is ok.
plot_frame = pd.DataFrame({"parch" : ["Zero", "One ore more"]})
not_survived = [parch_frame[parch_frame["zeroparch"] == 1]["Survived"].value_counts()[0]]
not_survived.extend([parch_frame[parch_frame["zeroparch"] == 0]["Survived"].value_counts()[0]])
survived = [parch_frame[parch_frame["zeroparch"] == 1]["Survived"].value_counts()[1]]
survived.extend([parch_frame[parch_frame["zeroparch"] == 0]["Survived"].value_counts()[1]])
plot_frame = plot_frame.assign(not_survived = not_survived, survived = survived)
percentage_not = [plot_frame.iloc[0]["not_survived"]/sum(plot_frame.iloc[0][["not_survived", "survived"]])]
percentage_not.extend([plot_frame.iloc[1]["not_survived"]/sum(plot_frame.iloc[1][["not_survived", "survived"]])])
percentage_yes = [plot_frame.iloc[0]["survived"]/sum(plot_frame.iloc[0][["not_survived", "survived"]])]
percentage_yes.extend([plot_frame.iloc[1]["survived"]/sum(plot_frame.iloc[1][["not_survived", "survived"]])])
percentage_not = list(map(lambda x : str(round(100*x, ndigits = 2)) + "%", percentage_not))
percentage_yes = list(map(lambda x : str(round(100*x, ndigits = 2)) + "%", percentage_yes))
plot_frame = plot_frame.assign(percentage_not = percentage_not, percentage_yes = percentage_yes)

plot_frame[["parch", "not_survived", "survived"]].pivot_table(index = "parch").plot.barh(color = ["darkslategray", "darkcyan"], xlabel = "counts", title = "Survivors, zero parch vs. one or more.")

round(100*(65.63 - 48.83)/48.83, 2)
# Thte percentage of non survivors is a 34.41% highter among the passengers with
# no parents nor children aboard the boat.

# Now let's add a new variable to the train dataframe which takes the value
# 0 if the observation take the value zero for teh parch variable and the
# sibsp variable and 1 in any other case.

family_df = train_ds[["Survived", "SibSp", "Parch"]]



def compare(x, y):
    if x == 0 and y == 0:
        result = 0
    else:
        result = 1
    return(result)


test = train_ds[["SibSp", "Parch"]]
test.apply(lambda x : compare(x.SibSp, x.Parch), axis = 1)
test.assign(familyAboard = test.apply(lambda x : compare(x.SibSp, x.Parch), axis = 1))


# Now let's add the new variable to the train_ds dataset
train_ds = train_ds.assign(familyAboard = train_ds.apply(lambda x : compare(x.SibSp, x.Parch), axis = 1))

train_ds[["familyAboard", "Survived"]].value_counts()
selection0 = train_ds["familyAboard"] == 0
selection1 = train_ds["familyAboard"] == 1
counts0 = train_ds[selection0]["Survived"].value_counts()
counts1 = train_ds[selection1]["Survived"].value_counts()

survived = counts0
plot_frame = pd.DataFrame({"familyAboard" : ["no", "yes"], "survived" : [counts0[1], counts1[1]], "not survived" : [counts0[0], counts1[0]]})
plot_frame.pivot_table(index = "familyAboard").plot.barh(color = ["darkslategray", "darkcyan"], xlabel = "counts", title = "Survivors with/without faimily aboard the boat")

percentage_yes = [round(100*plot_frame.iloc[0]["survived"]/sum(plot_frame.iloc[0][["survived", "not survived"]]), 2)]
percentage_yes.extend([round(100*plot_frame.iloc[1]["survived"]/sum(plot_frame.iloc[1][["survived", "not survived"]]), 2)])
percentage_not = [round(100*plot_frame.iloc[0]["not survived"]/sum(plot_frame.iloc[0][["survived", "not survived"]]), 2)]
percentage_not.extend([round(100*plot_frame.iloc[1]["not survived"]/sum(plot_frame.iloc[1][["survived", "not survived"]]), 2)])

percentage_yes = list(map(lambda x : str(x) + "%", percentage_yes))
percentage_not = list(map(lambda x : str(x) + "%", percentage_not))

plot_frame = plot_frame.assign(percentage_yes = percentage_yes)
plot_frame = plot_frame.assign(percentage_not = percentage_not)


# Column 9: Ticket

print(train_ds["Ticket"].head(10))
print("Number of unique values: ", len(train_ds["Ticket"].unique()))
print("Number of missing values: ", sum(train_ds["Ticket"].isnull()))


counts = train_ds["Ticket"].value_counts()
print(counts.head())
print("Number of tickets which appear more than once: ", len(counts[counts > 1]))

counts = train_ds["Ticket"].value_counts()
print(counts[counts > 1].value_counts())


# Column 10: Fare

print(train_ds["Fare"].head())
print("Number of unique values: ", len(train_ds["Fare"].unique()))
print("Number of missing values: ", sum(train_ds["Fare"].isnull()))

print({"min" : train_ds["Fare"].min(),
       "25th percentile" : train_ds["Fare"].quantile(0.25),
       "median" : train_ds["Fare"].quantile(0.5),
       "75th percentile" : train_ds["Fare"].quantile(0.75),
       "90th percentile" : train_ds["Fare"].quantile(0.90),
       "95th percentile" : train_ds["Fare"].quantile(0.95),
       "99th percentile" : train_ds["Fare"].quantile(0.99),
       "max" : train_ds["Fare"].max()})


plt.hist(train_ds["Fare"], bins = 15, color = 'tan', edgecolor = 'black')
plt.xlabel('Fare')
plt.ylabel('Frequency')
plt.title("Ticket's fare histogram")

# There are no missing values but we have at least one observation with a Fare
# of zero  which we could consider as missing, since no fare should be zero, 
# except for the crew members.

len(train_ds.loc[train_ds["Fare"] == 0]["Fare"])

zero_fare_loc = (train_ds.iloc[train_ds["Fare"] == 0].index)
train_ds.iloc[zero_fare_loc[0]]
train_ds.iloc[zero_fare_loc[1]]

# Let's print all the classes for the passangers without fare, so we can see
# if there is a bias towards some concrete class.
train_ds.iloc[zero_fare_loc]["Pclass"].value_counts()

# Let's do the dame with survived
train_ds.iloc[zero_fare_loc]["Survived"].value_counts()

# It maintains the general proportion? Check it.
train_ds["Survived"].value_counts()

# General proportion
100*train_ds["Survived"].value_counts()/train_ds["Survived"].value_counts().sum()

100*train_ds.iloc[zero_fare_loc]["Survived"].value_counts()/train_ds.iloc[zero_fare_loc]["Survived"].value_counts().sum()


# Convert the 15 observations to nan.
train_ds.loc[zero_fare_loc, "Fare"] = np.nan

# Column 11: Cabin

train_ds["Cabin"].head()
train_ds["Cabin"].value_counts()
train_ds["Cabin"].value_counts(dropna = False)

len(train_ds["Cabin"].unique())
# 148 unique values

# How many different letters there are? Could be each letter be associated with
# a different zone in the boat? How many numbers has each letter?

train_ds.loc[train_ds["Cabin"].isnull() == True, "Cabin"].index
len(train_ds.loc[train_ds["Cabin"].isnull() == True, "Cabin"].index)
# 687 observations have a null value for this variable.

# To being able to explore the content of the variable with head, let's store
# in a variable the indexes of the observations that are not null.

# indexes without nulls
not_null_index = train_ds.loc[train_ds["Cabin"].isnull() == False, "Cabin"].index

train_ds.iloc[not_null_index]["Cabin"].head(25)

# So the first thing we can see is that there are observations with more than obe
# code associated, and that even more, there are observations with cabin codes
# that beguin with different letters which is going to complicate more to compile
# only the letters.
# Let's explore how to do this
train_ds.iloc[27]["Cabin"]
len(train_ds.iloc[27]["Cabin"])
train_ds.iloc[27]["Cabin"].split(" ")

# So split could help to get all the letters from the cabins codes.

# The next line of code would give us the letter of the cabin's code after
# using split()

train_ds.iloc[1]["Cabin"].split(" ")[0][0]

# So now let's go with a loop
cabin_letters = []
for i in not_null_index[0:10:1]:
    splitted = train_ds.iloc[i]["Cabin"].split(" ")
    if (len(splitted) > 1):
        print(len(splitted), splitted)
        for j in range(0, len(splitted)):
            print(splitted[j], splitted[j][0])
            cabin_letters.append(splitted[j][0])
    else:
        print(splitted[0][0])
        cabin_letters.append(splitted[0][0])

# We now should have 12 letters in cabin letters
len(cabin_letters)

# Let's go now with the full version
cabin_letters = []
for i in not_null_index:
    splitted = train_ds.iloc[i]["Cabin"].split(" ")
    if (len(splitted) > 1):
        for j in range(0, len(splitted)):
            cabin_letters.append(splitted[j][0])
    else:
        cabin_letters.append(splitted[0][0])


pd.DataFrame({"letter" : cabin_letters}).value_counts()

# For each letter, how many different numbers are?
# For knowing this, let's store all the different numbers associated to each
# one of the letters.
 
# We will need an object which stores an array of numbers for each one of the letters

test = {"A" : [], "B" : [], "C" : []}
test["A"].append(71)

# This variable will store all the indexes with codes that contain a given letter

# First let's store all the cabin codes in an single dimension array 
cabins_raw = []
for i in not_null_index:
    splitted = train_ds.iloc[i]["Cabin"].split(" ")
    if (len(splitted) > 1):
        for j in range(0, len(splitted)):
            cabins_raw.append(splitted[j])
    else:
        cabins_raw.append(splitted[0])


unique_letters = pd.DataFrame({"letter" : cabin_letters}).value_counts().index
letters_dict = {}
for i in unique_letters:
    letters_dict[i[0]] = []

# Once we have the dictionary object to store the digits let's go over the 
# cabins_raw list and process them
for i in cabins_raw:
    # Some of the observations only have a letter without numbers,
    # with this line we aboid possible troubles with them.
    if (len(i) > 1):
        letters_dict[i[0]].append(i[1:len(i)])
        

# Let's remember the keys of the dictionary
for key in letters_dict:
    print(key)


# FIrst let's explore the lengths for all the keys
for key in letters_dict:
    print(key, len(letters_dict[key]))
    
# All are unique values for each letter?
pd.DataFrame(letters_dict["C"]).value_counts()
len(pd.DataFrame({"one" : letters_dict["C"]})["one"].unique())
len(pd.DataFrame(letters_dict["C"]).value_counts().index)


# For each leter let's see the maximum number of repetitions of each digit
for key in letters_dict:
    print(key, pd.DataFrame(letters_dict[key]).value_counts().head(1))


# Searching for information online, we discover that the letters represent the
# deck in which each cabin was located.
#
# Let's then change all the null values to a new category "U" from unkown.

null_indexes = train_ds.loc[train_ds["Cabin"].isnull() == True, "Cabin"].index

# We need to create a new variable that stores only the first letter of each
# cabin and a U for the unknon observations
#
# Before attemting this, let's check if when splitted variable had a length 
# bigger than one, in all the cases the observations had the same letter
for i in not_null_index:
    splitted = train_ds.iloc[i]["Cabin"].split(" ")
    if (len(splitted) > 1):
        print(splitted)


# When an observation contains more than one cabin number let's only take the 
# first letter.
new_variable = []
# Let's start making all the observations unknown
for i in range(0, len(train_ds)):
    new_variable.append('U')
    
for i in not_null_index:
    splitted = train_ds.iloc[i]["Cabin"]
    if len(splitted) > 1:
        new_variable[i] = splitted[0][0]
    else:
        new_variable[i] = splitted[0]


# Lastly let's add the variable to the dataset
train_ds["cabin_deck"] = new_variable


# Column 12: Embarked

train_ds["Embarked"].head()
train_ds["Embarked"].unique()
train_ds["Embarked"].value_counts(dropna = False)

# Searching online it's well known that both missing embarked at Southampton
# S : Southampton (England)
# C : Cherbourg (France)
# Q : Queenstown (Ireland)

































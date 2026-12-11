#Splitting the data into training and testing data

#making sure my code is reproducible if anyone runs it
set.seed(2026)

#loading the caret package which helps with data splitting
library(caret)

# using 70% of observations for the training set so i have more data available 
#to compare the models against
train_index <- createDataPartition(telco_model$Churn, p = 0.7, list = FALSE)

#creating the training set
training_data <- telco_model[train_index, ]

#creating the testing set  
testing_data <- telco_model[-train_index, ]


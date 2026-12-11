#Full code 

#packages
library(caret)
library(pROC)
library(MASS)
library(randomForest)
library(keras3)


#My data cleaning steps

#I loaded the data using
telco <- read.csv("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")

head(telco)

names(telco)

table(telco$Churn)

# I checked to see if there were missing values in the dataset
colSums(is.na(telco))

# I checked the datasets dimensions
dim(telco)

#Checking to see if there are missing values
telco[is.na(telco$TotalCharges),]

#Replacing all the missing values with zero
telco$TotalCharges[is.na(telco$TotalCharges)]<-0

#STEPS OF CONVERTING THE DATA

#Here I am checking the observations, variables and structure of the dataset
str(telco)

# After confirming categorical variables in the dataset, i am converting them
#into numerical factors to fit classification models against.
telco$gender <- as.factor(telco$gender)
telco$SeniorCitizen <- as.factor(telco$SeniorCitizen)
telco$Partner <- as.factor(telco$Partner)
telco$Dependents <- as.factor(telco$Dependents)
telco$PhoneService <- as.factor(telco$PhoneService)
telco$MultipleLines <- as.factor(telco$MultipleLines)
telco$InternetService <- as.factor(telco$InternetService)
telco$OnlineSecurity <- as.factor(telco$OnlineSecurity)
telco$OnlineBackup <- as.factor(telco$OnlineBackup)
telco$DeviceProtection <- as.factor(telco$DeviceProtection)
telco$TechSupport <- as.factor(telco$TechSupport)
telco$StreamingTV <- as.factor(telco$StreamingTV)
telco$StreamingMovies <- as.factor(telco$StreamingMovies)
telco$Contract <- as.factor(telco$Contract)
telco$PaperlessBilling <- as.factor(telco$PaperlessBilling)
telco$PaymentMethod <- as.factor(telco$PaymentMethod)
telco$Churn <- as.factor(telco$Churn)

# Checking to see if the data types have been updated
str(telco)

# Getting the variables which caused NA coefficients in glm and the warning
# "variables are collinear" in LDA model because they have perfect collinearity.
no_internet_cols <- c("OnlineSecurity", "OnlineBackup", "DeviceProtection",
                      "TechSupport", "StreamingTV", "StreamingMovies")

#Replacing "No internet service" with just "No"
for (col in no_internet_cols) {
  levels(telco[[col]])[levels(telco[[col]]) == "No internet service"] <- "No"
}

#Replacing "No phone service" with just "No"
levels(telco$MultipleLines)[levels(telco$MultipleLines) == "No phone service"] <- "No"

# Making sure the columns have 2 levels
str(telco)


# Here i removed the unnecessary identifier customerID as it is not a predictor
#value, and it may cause the models to learn patterns that defer from the pattern
#that recognises why customers leave
telco_model <- telco[, !names(telco) %in% "customerID"]



#Splitting the data into training and testing data

#making sure my code is reproducible if anyone runs it
set.seed(2026)

# using 70% of observations for the training set so i have more data available
#to compare the models against
train_index <- createDataPartition(telco_model$Churn, p = 0.7, list = FALSE)

#creating the training set
training_data <- telco_model[train_index, ]

#creating the testing set
testing_data <- telco_model[-train_index, ]

nrow(training_data)

nrow(testing_data)


#Model fitting

#Starting with logistic regression as the first model, it is the glm model

# Using the training data to fit glm
logistic_model <- glm(Churn ~ ., data = training_data, family = binomial)

summary(logistic_model)

#checking there are no na coefficients left as i fixed collinearity in script
#data cleaning.R
alias(logistic_model)

# getting odds ratio to analyse in my report
round(exp(coef(logistic_model)), 3)

# using the logistic regression model on the test set
log_prob <- predict(logistic_model, newdata = testing_data, type = "response")
log_pred <- factor(ifelse(log_prob > 0.5, "Yes", "No"), levels = c("No", "Yes"))

confusionMatrix(log_pred, testing_data$Churn, positive = "Yes")

log_roc <- roc(testing_data$Churn, log_prob, levels = c("No", "Yes"), direction = "<")
auc(log_roc)



#Fitting the next model LDA which is Linear Discriminant Analysis
lda_model <- lda(Churn ~ ., data = training_data)
lda_model

lda_pred <- predict(lda_model, newdata = testing_data)
lda_prob <- lda_pred$posterior[, "Yes"]

confusionMatrix(lda_pred$class, testing_data$Churn, positive = "Yes")

lda_roc <- roc(testing_data$Churn, lda_prob, levels = c("No", "Yes"), direction = "<")
auc(lda_roc)



# Fitting model 3 Random forest which is the machine learning model
set.seed(2026)

rf_model <- randomForest( Churn ~ ., data = training_data, ntree = 500, importance = TRUE)

rf_model

#Evaluating the random forest to compare with LDA and GLM
rf_pred <- predict(rf_model, newdata = testing_data, type = "class")

rf_prob <- predict(rf_model, newdata = testing_data, type = "prob")[, "Yes"]

confusionMatrix(rf_pred, testing_data$Churn, positive = "Yes")

rf_roc <- roc(testing_data$Churn, rf_prob, levels = c("No", "Yes"), direction = "<")

auc(rf_roc)



#Model 4 which is Neural Network and is the deep learning model
set_random_seed(2026)

# turning factors into the numbers needed in neural network.
x_train <- model.matrix(Churn ~ ., data = training_data)[, -1]
x_test  <- model.matrix(Churn ~ ., data = testing_data)[, -1]

# Using the training sets mean and sd to scale predictor values
train_mean <- apply(x_train, 2, mean)
train_sd   <- apply(x_train, 2, sd)
x_train <- scale(x_train, center = train_mean, scale = train_sd)
x_test  <- scale(x_test,  center = train_mean, scale = train_sd)


y_train <- as.numeric(training_data$Churn == "Yes")

#2 hidden layers in the network with ReLU dropout to minimise overfitting
nn_model <- keras_model_sequential(input_shape = ncol(x_train)) |>
  layer_dense(units = 32, activation = "relu") |>
  layer_dropout(rate = 0.3) |>
  layer_dense(units = 16, activation = "relu") |>
  layer_dropout(rate = 0.3) |>
  layer_dense(units = 1, activation = "sigmoid")


nn_model |> compile(
  optimizer = optimizer_adam(learning_rate = 0.001),
  loss = "binary_crossentropy",
  metrics = "accuracy"
)

# early stopping ends training when validation loss stops improving
history <- nn_model |> fit(
  x_train, y_train,
  epochs = 100,
  batch_size = 32,
  validation_split = 0.2,
  callbacks = list(callback_early_stopping(monitor = "val_loss", patience = 10,
                                           restore_best_weights = TRUE)),
  verbose = 1
)

plot(history)

# Evaluating neural network on the test set
nn_prob <- as.vector(predict(nn_model, x_test))
nn_pred <- factor(ifelse(nn_prob > 0.5, "Yes", "No"), levels = c("No", "Yes"))

confusionMatrix(nn_pred, testing_data$Churn, positive = "Yes")

nn_roc <- roc(testing_data$Churn, nn_prob, levels = c("No", "Yes"), direction = "<")
auc(nn_roc)



#Here we will compare all of the models as they have been successfully fitted
#in a table

# Retrieving and saving all models confusion matrix
log_cm <- confusionMatrix(log_pred, testing_data$Churn, positive = "Yes")
lda_cm <- confusionMatrix(lda_pred$class, testing_data$Churn, positive = "Yes")
rf_cm  <- confusionMatrix(rf_pred, testing_data$Churn, positive = "Yes")
nn_cm  <- confusionMatrix(nn_pred, testing_data$Churn, positive = "Yes")
cms <- list(log_cm, lda_cm, rf_cm, nn_cm)

# using the model results to construct the table
model_comparison <- data.frame(
  Model = c("GLM", "LDA", "Random Forest", "Neural Network"),
  Accuracy          = sapply(cms, function(cm) cm$overall["Accuracy"]),
  Sensitivity       = sapply(cms, function(cm) cm$byClass["Sensitivity"]),
  Specificity       = sapply(cms, function(cm) cm$byClass["Specificity"]),
  Balanced_Accuracy = sapply(cms, function(cm) cm$byClass["Balanced Accuracy"]),
  AUC = c(as.numeric(auc(log_roc)), as.numeric(auc(lda_roc)),
          as.numeric(auc(rf_roc)),  as.numeric(auc(nn_roc)))
)
model_comparison[, -1] <- round(model_comparison[, -1], 4)

model_comparison

# Here i am creating a folder that may not exsist so others can run the code too
dir.create("results/tables", recursive = TRUE, showWarnings = FALSE)
write.csv(model_comparison, "results/tables/model_comparison.csv", row.names = FALSE)


#Adding ROC plot for visualisation discussion in report

dir.create("results/figures", recursive = TRUE, showWarnings = FALSE)

png("results/figures/roc_curves.png", width = 900, height = 800, res = 130)
plot(log_roc, col = "pink", lwd = 2, legacy.axes = TRUE,
     main = "ROC curves on the test set")
plot(lda_roc, col = "yellow",      lwd = 2, add = TRUE)
plot(rf_roc,  col = "green", lwd = 2, add = TRUE)
plot(nn_roc,  col = "orange",       lwd = 2, add = TRUE)
legend("bottomright", lwd = 2,
       col = c("pink", "yellow", "green", "orange"),
       legend = c(sprintf("GLM (AUC = %.3f)",            auc(log_roc)),
                  sprintf("LDA (AUC = %.3f)",            auc(lda_roc)),
                  sprintf("Random Forest (AUC = %.3f)",  auc(rf_roc)),
                  sprintf("Neural Network (AUC = %.3f)", auc(nn_roc))))
dev.off()



#neural network training figure
ggplot2::ggsave("results/figures/nn_training_history.png",
                plot(history), width = 7, height = 5, dpi = 130)

#random forest figure
png("results/figures/rf_importance.png", width = 900, height = 700, res = 130)
varImpPlot(rf_model, n.var = 10, main = "Random forest: top 10 predictors")
dev.off()
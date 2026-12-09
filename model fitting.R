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
library(pROC)

log_prob <- predict(logistic_model, newdata = testing_data, type = "response")
log_pred <- factor(ifelse(log_prob > 0.5, "Yes", "No"), levels = c("No", "Yes"))

confusionMatrix(log_pred, testing_data$Churn, positive = "Yes")

log_roc <- roc(testing_data$Churn, log_prob, levels = c("No", "Yes"), direction = "<")
auc(log_roc)

#Fitting the next model LDA which is Linear Discriminant Analysis
library(MASS)

lda_model <- lda(Churn ~ ., data = training_data)
lda_model

lda_pred <- predict(lda_model, newdata = testing_data)
lda_prob <- lda_pred$posterior[, "Yes"]

confusionMatrix(lda_pred$class, testing_data$Churn, positive = "Yes")

lda_roc <- roc(testing_data$Churn, lda_prob, levels = c("No", "Yes"), direction = "<")
auc(lda_roc)

# Fitting model 3 Random forest which is the machine learning model
library(randomForest)

set.seed(2026)

rf_model <- randomForest( Churn ~ ., data = training_data, ntree = 500, importance = TRUE)

rf_model

#Evaluating the random forest to compare with LDA and GLM
rf_pred <- predict(rf_model, newdata = testing_data, type = "class")

rf_prob <- predict(rf_model, newdata = testing_data, type = "prob")[, "Yes"]

confusionMatrix(rf_pred, testing_data$Churn, positive = "Yes")

rf_roc <- roc(testing_data$Churn, rf_prob, levels = c("No", "Yes"), direction = "<")

auc(rf_roc)
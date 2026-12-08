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
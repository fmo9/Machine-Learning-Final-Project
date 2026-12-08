#Starting with logistic regression as the first model, it is the glm model

# Using the training data to fit glm
logistic_model <- glm(Churn ~ ., data = training_data, family = binomial)

summary(logistic_model)

#the alias shows coefficients are na because there is perfect collinearity betweeen
# no internet service and no phone service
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
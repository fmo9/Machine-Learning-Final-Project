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

#Model 4 which is Neural Network and is the deep learning model

library(keras3)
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
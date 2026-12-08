#My data cleaning steps

#I loaded the data using 
telco <- read.csv("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")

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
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

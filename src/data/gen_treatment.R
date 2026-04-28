################################################################################
# Libraries
################################################################################
library(dplyr)
library(fastDummies)
library(data.table)


################################################################################
# Non-Random + Mildy Imbalanced
################################################################################
gen_treatment = function(data) {
  
  beta = c(
    -1.4,     # intercept
    0.0015,   # age squared
    -0.1,     # sex = female
    -0.5,     # prior condition 
    0.03,     # BMI
    0.001     # age squared * prior condition
  )
  
  data.matrix = data %>%
    mutate(
      age = (age - 25)^2,
      v1 = v1 - 30,
      interaction = age * prior_condition,
      intercept = 1
    ) %>%
    dplyr::select(intercept, age, sex_female, prior_condition, v1, interaction) %>%
    as.matrix()
  probabilities = 1 / (1 + exp(-data.matrix %*% beta))
  
  data = data %>% 
    mutate(treatment = rbinom(nrow(data), 1, probabilities)) 
  return(data)
}

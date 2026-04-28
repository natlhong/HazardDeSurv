# Beta coefficients for those without treatment -----------
define_beta = function(latent_health = 0,
                       latent_genmark = 0,
                       latent_resistance = 0,
                       age = 0.01,
                       sex_female = -0.1,
                       smoker_current = 0.3,
                       smoker_ex = 0.15,
                       prior_condition = 0.5,
                       v1 = 0.02,
                       v2 = 0.03,
                       v3 = 0.05,
                       v4 = -0.05,
                       v5 = 0.08){
  
  covariate_list = c(latent_health = latent_health,
                     latent_genmark = latent_genmark,
                     latent_resistance = latent_resistance,
                     age = age,
                     sex_female = sex_female,
                     smoker_current = smoker_current,
                     smoker_ex = smoker_ex,
                     prior_condition = prior_condition,
                     v1 = v1,
                     v2 = v2,
                     v3 = v3,
                     v4 = v4,
                     v5 = v5)
  
  return(unname(covariate_list))
}

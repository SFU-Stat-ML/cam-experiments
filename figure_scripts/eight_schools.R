# Project: Compound-Auxiliary Metropolis - accompanyinig experiments
# File:    Generate figures for the eight schools experiment
# Authors: Renny Doig and Liangliang Wang


# Preliminaries ================================================================

rm(list=ls())
library(tidyverse)
library(scales)
library(cowplot)

# Read in data
dir <- "../results/eight_schools/"
cw_res <- map(list.files(paste0(dir,"componentwise/")), ~read_csv(paste0(dir,"componentwise/",.), col_types = cols())) %>%
  list_rbind()
fb_res <- map(list.files(paste0(dir,"fullblock/")), ~read_csv(paste0(dir,"fullblock/",.), col_types = cols())) %>%
  list_rbind()
mh_res <- map(list.files(paste0(dir,"MH/")), ~read_csv(paste0(dir,"MH/",.), col_types = cols())) %>%
  list_rbind()
mtm_res <- map(list.files(paste0(dir,"MTM/")), ~read_csv(paste0(dir,"MTM/",.), col_types = cols())) %>%
  list_rbind()
nuts_res <- map(list.files(paste0(dir,"NUTS/")), ~read_csv(paste0(dir,"NUTS/",.), col_types = cols())) %>%
  list_rbind()

cam_res <- bind_cols(cw_res, method="CW") %>%
  bind_rows(bind_cols(fb_res, method="FB"))


# facet labels 
aux_labels <- c("ASMC-0:R", "ASMC-R", "Discrete")
names(aux_labels) <- c("ASMC-all", "ASMC-post", "Discrete")

scope_labels <- c("Component-wise", "Full-block")
names(scope_labels) <- c("CW", "FB")



# Figure 7 =====================================================================

param_names <- c("theta1", "theta2", "theta3", "theta4", "theta5", "theta6", "theta7", "theta8", "mu", "tau")

cam_summ <- cam_res %>%
  mutate(mean_rhat = rowMeans(select(., starts_with("Rhat.")), na.rm = TRUE)) %>%
  filter(mean_rhat <= 1.05) %>%
  pivot_longer(cols = starts_with("ESS."), 
               names_to = "parameter", 
               values_to = "ESS") %>%
  mutate(parameter = str_remove(parameter, "ESS\\.") |> as.integer(),
         parameter = factor(parameter,
                            levels = 1:10,
                            labels = param_names)) %>%
  group_by(method, M, sampler, parameter) %>%
  summarise(median = median(ESS, na.rm = TRUE),
            lower = quantile(ESS, 0.05, na.rm = TRUE),
            upper = quantile(ESS, 0.95, na.rm = TRUE),
            n_reps = n(),
            .groups = "drop") %>%
  filter(n_reps > 5)

cam_summ %>%
  ggplot(aes(x=parameter, colour=factor(M))) +
  geom_point(aes(y=median), position=position_dodge(1)) +
  geom_segment(aes(y=lower, yend=upper), position=position_dodge(1)) +
  facet_grid(method~sampler, labeller=labeller(sampler=aux_labels, method=scope_labels)) +
  labs(y="ESS per iteration") +
  scale_colour_manual(values=viridis::magma(5, begin=0.2, end=0.9),
                      name = "No. candidates") +
  scale_x_discrete(labels = c(expression(theta[1]), expression(theta[2]),
                              expression(theta[3]), expression(theta[4]),
                              expression(theta[5]), expression(theta[6]),
                              expression(theta[7]), expression(theta[8]),
                              expression(mu), expression(tau)),
                   name = "Parameter") +
  theme(panel.background = element_rect(colour="black", fill="white"),
        panel.grid.major = element_line(colour="grey85"),
        panel.grid.minor = element_line(colour="grey95"),
        legend.position = "bottom")
  
ggsave("Fig7.pdf", width=7.5, height=5, units="in", dpi=900)
ggsave("Fig7.eps", width=7.5, height=5, units="in", dpi=900)


# Figure 8 =====================================================================

cam_res %>%
  filter(sampler=="ASMC-all", M==10000, method=="Full") %>%
  mutate(method = "CAM") %>%
  bind_rows(bind_cols(filter(mtm_res, M==10000), method="MTM")) %>%
  bind_rows(bind_cols(mh_res, method="MH")) %>%
  bind_rows(bind_cols(nuts_res, method="NUTS")) %>%
  mutate(mean_rhat = rowMeans(select(., starts_with("Rhat.")), na.rm = TRUE)) %>%
  filter(mean_rhat <= 1.05) %>%
  pivot_longer(cols = starts_with("ESS."), 
               names_to = "parameter", 
               values_to = "ESS") %>%
  mutate(parameter = str_remove(parameter, "ESS\\.") |> as.integer(),
         parameter = factor(parameter,
                            levels = 1:10,
                            labels = param_names)) %>%
  group_by(method, M, sampler, parameter) %>%
  summarise(median = median(ESS, na.rm = TRUE),
            lower = quantile(ESS, 0.05, na.rm = TRUE),
            upper = quantile(ESS, 0.95, na.rm = TRUE),
            n_reps = n(),
            .groups = "drop") %>%
  filter(n_reps > 5) %>%
  ggplot(aes(x=parameter, colour=factor(method))) +
  geom_point(aes(y=median), position=position_dodge(1), size=2) +
  geom_segment(aes(y=lower, yend=upper), position=position_dodge(1), linewidth=1) +
  labs(y="ESS per iteration") +
  scale_colour_manual(values=viridis::plasma(4, begin=0.2, end=0.9),
                      name = "Sampler") +
  scale_x_discrete(labels = c(expression(theta[1]), expression(theta[2]),
                              expression(theta[3]), expression(theta[4]),
                              expression(theta[5]), expression(theta[6]),
                              expression(theta[7]), expression(theta[8]),
                              expression(mu), expression(tau)),
                   name = "Parameter") +
  theme(panel.background = element_rect(colour="black", fill="white"),
        panel.grid.major = element_line(colour="grey85"),
        panel.grid.minor = element_line(colour="grey95"),
        legend.position = "bottom")
ggsave("Fig8.pdf", width=7.5, height=2.5, units="in", dpi=900)
ggsave("Fig8.eps", width=7.5, height=2.5, units="in", dpi=900)

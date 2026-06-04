# Project: Compound Auxiliary Metropolis - accompanying experiments
# File:    Generate figures for banana distribution experiment
# Authors: Renny Doig and Liangliang Wang


# Preliminaries ----------------------------------------------------------------

rm(list=ls())
library(tidyverse)
library(mcmcse)
library(cowplot)


# Read in data
dir <- "../results/banana/"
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



# Figure 5 =====================================================================

p1 <- cam_res %>%
  filter(Rhat.1 <= 1.05) %>%
  group_by(B, M, method, sampler) %>%
  summarise(med = quantile(ESS.1, probs=0.5),
            L50 = quantile(ESS.1, probs=0.25),
            U50 = quantile(ESS.1, probs=0.75),
            L90 = quantile(ESS.1, probs=0.05),
            U90 = quantile(ESS.1, probs=0.95)) %>%
  ungroup() %>%
  ggplot(aes(x=factor(B), colour=factor(M))) +
  geom_point(aes(y=med), position=position_dodge(0.75)) +
  geom_segment(aes(y=L90, yend=U90), position=position_dodge(0.75)) +
  facet_grid(method~sampler,
             labeller=labeller(method=scope_labels, sampler=aux_labels)) +
  scale_colour_manual(values=viridis::magma(5, begin=0.1, end=0.85)) +
  labs(x="Non-Gaussianity parameter (B)", y="ESS per iteration",
       colour = "No. candidates") +
  theme(panel.background = element_rect(fill="white", colour="black"),
        panel.grid.major = element_line(colour="grey85"),
        panel.grid.minor = element_line(colour="grey95"))
p1
ggsave("Fig5.pdf", width=7.5, height=5, units="in", dpi=900)
ggsave("Fig5.eps", width=7.5, height=5, units="in", dpi=900)




# Figure 6 =====================================================================

# Choose an MTM setting for the figure
mtm_res %>%
  filter(Rhat.1 <= 1.05) %>%
  ggplot(aes(x=factor(B), y=ESS.1, colour=factor(M))) +
  geom_boxplot(outlier.size = 0.5)
  
# M=10000 is best

  

# Compile all results

p2 <- cam_res %>%
  filter(method=="FB", M==1000, sampler=="Discrete") %>%
  bind_rows(bind_cols(mh_res, method="MH")) %>%
  bind_rows(bind_cols(nuts_res, method="NUTS")) %>%
  bind_rows(bind_cols(filter(mtm_res, M==10000), method="MTM")) %>%
  filter(Rhat.1 <= 1.05) %>%
  group_by(method, B) %>%
  summarise(med = quantile(ESS.1, probs=0.5),
            L90 = quantile(ESS.1, probs=0.05),
            U90 = quantile(ESS.1, probs=0.95)) %>%
  ungroup() %>%
  ggplot(aes(x=B, colour=method)) +
  geom_point(aes(y=med), position=position_dodge(0.15), size=2) +
  geom_segment(aes(y=L90, yend=U90), position=position_dodge(0.15), linewidth=1) +
  scale_colour_manual(values = viridis::plasma(4, begin=0.2, end=0.9),
                      labels = c("CAM", "MH", "MTM", "NUTS")) +
  labs(x="Non-Gaussianity parameter (B)", y="ESS per iteration", colour="Method") +
  scale_x_continuous(labels = function(x) parse(text = paste0("10^", x))) +
  theme(panel.background = element_rect(fill="white", colour="black"),
        panel.grid.major = element_line(colour="grey85"),
        panel.grid.minor = element_line(colour="grey95"),
        legend.position = "bottom")
p2
ggsave("Fig6.pdf", width=7.5, height=2.5, units="in", dpi=900)
ggsave("Fig6.eps", width=7.5, height=2.5, units="in", dpi=900)

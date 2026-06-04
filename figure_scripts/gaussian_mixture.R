# Project: Compound Auxiliary Metropolis - accompanying experiments
# File:    Generate figures for the gaussian mixture experiment
# Authors: Renny Doig and Liangliang Wang


# Preliminaries ----------------------------------------------------------------

rm(list=ls())
library(tidyverse)
library(ggsci)

# read in data
dir <- "../results/gaussian_mixture/"
res_cw <- map(list.files(paste0(dir,"componentwise/")), ~read_csv(paste0(dir,"componentwise/",.), col_types=cols())) %>%
  list_rbind()
res_fb <- map(list.files(paste0(dir,"fullblock/")), ~read_csv(paste0(dir,"fullblock/",.), col_types=cols())) %>%
  list_rbind()
res_mh <- map(list.files(paste0(dir,"MH/")), ~read_csv(paste0(dir,"MH/",.), col_types=cols())) %>%
  list_rbind()
res_mtm <- map(list.files(paste0(dir,"MTM/")), ~read_csv(paste0(dir,"MTM/",.), col_types=cols())) %>%
  list_rbind()
res_nuts <- map(list.files(paste0(dir,"NUTS/")), ~read_csv(paste0(dir,"NUTS",.), col_types=cols())) %>%
  list_rbind()


# Figure 3 ---------------------------------------------------------------------

bind_cols(res_cw, mode="Component-wise") %>%
  bind_rows(bind_cols(res_fb, mode="Full-block")) %>%
  group_by(sampler, M, dist, mode) %>%
  summarise(med = quantile(KS, probs=0.5),
            L50 = quantile(KS, probs=0.25),
            U50 = quantile(KS, probs=0.75),
            L90 = quantile(KS, probs=0.05),
            U90 = quantile(KS, probs=0.95)) %>%
  ungroup() %>%
  mutate(sampler = ifelse(sampler=="ASMC-all", "ASMC-0:R", ifelse(sampler=="ASMC-post", "ASMC-R", sampler))) %>%
  ggplot(aes(x=dist, colour=as.factor(M))) +
  geom_point(aes(y=med), position=position_dodge(3.5)) +
  geom_segment(aes(y=L90, yend=U90), linewidth=0.5, position=position_dodge(3.5)) +
  facet_grid(mode~sampler) +
  scale_color_manual(values = viridis::magma(5, begin=0.1, end=0.85)) +
  labs(x=expression("Intermodal distance parameter (" * delta * ")"), y="Kolmogorov-Smirnov Distance", colour="No. candidates") +
  theme(panel.background = element_rect(fill="white", colour="black"),
        panel.grid.major = element_line("grey85"),
        panel.grid.minor = element_line("grey95"),
        legend.position = "bottom")
ggsave("Fig3.pdf", width=7.5, height=5, units="in", dpi=900)
ggsave("Fig3.eps", width=7.5, height=5, units="in", dpi=900)

# use CW ASMC-0:R w/ M=10



# Figure 4 ---------------------------------------------------------------------

# MTM results
res_mtm %>%
  group_by(M, dist) %>%
  summarise(med = quantile(KS, probs=0.5),
            L50 = quantile(KS, probs=0.25),
            U50 = quantile(KS, probs=0.75),
            L95 = quantile(KS, probs=0.025),
            U95 = quantile(KS, probs=0.975)) %>%
  ungroup() %>%
  ggplot(aes(x=dist, colour=as.factor(M))) +
  geom_point(aes(y=med), position=position_dodge(3.5)) +
  geom_segment(aes(y=L50, yend=U50), linewidth=1, position=position_dodge(3.5)) +
  geom_segment(aes(y=L95, yend=U95), linewidth=0.5, position=position_dodge(3.5)) +
  scale_color_startrek() +
  labs(x="Intermodal distance", y="KSD", colour="No. candidates") +
  theme(panel.background = element_rect(fill="grey95", colour="black"),
        panel.grid.major = element_line("grey75"),
        panel.grid.minor = element_line("grey85"),
        legend.position = "bottom")

# use M=2



# Joint plot 
filter(res_cw, sampler=="ASMC-all", M==10) %>%
bind_cols(method="CAM") %>%
  bind_rows(bind_cols(res_mh, method="MH")) %>%
  bind_rows(bind_cols(filter(res_mtm, M==2), method="MTM")) %>%
  bind_rows(bind_cols(res_nuts, method="NUTS")) %>%
  group_by(dist, method) %>%
  summarise(med = quantile(KS, probs=0.5),
            L50 = quantile(KS, probs=0.25),
            U50 = quantile(KS, probs=0.75),
            L90 = quantile(KS, probs=0.05),
            U90 = quantile(KS, probs=0.95)) %>%
  ungroup() %>%
  ggplot(aes(x=dist, colour=method)) +
  geom_point(aes(y=med), position=position_dodge(3.5), size=2) +
  geom_segment(aes(y=L90, yend=U90), linewidth=1, position=position_dodge(3.5)) +
  scale_color_manual(values = viridis::plasma(4, begin=0.2, end=0.9)) +
  labs(x=expression("Intermodal distance parameter (" * delta * ")"), 
       y="Kolmogorov-Smirnov Distance", colour="Sampler") +
  theme(panel.background = element_rect(fill="white", colour="black"),
        panel.grid.major = element_line("grey85"),
        panel.grid.minor = element_line("grey95"),
        legend.position = "bottom")
ggsave("Fig4.pdf", width=7.5, height=2.5, units="in", dpi=900)
ggsave("Fig4.eps", width=7.5, height=2.5, units="in", dpi=900)

#!/bin/bash
# EC2 user-data for PDC A2 (Ubuntu 24.04): Docker + Jenkins + Kaggle CLI. Log: /var/log/vm_setup.log
exec > /var/log/vm_setup.log 2>&1
set -eux

# 4 GB swap (docker build of the torch image + Jenkins + app on one VM)
if [ ! -f /swapfile ]; then
  fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y fontconfig openjdk-21-jre docker.io git python3-pip jq curl wget unzip

# Jenkins LTS
mkdir -p /etc/apt/keyrings
wget -O /etc/apt/keyrings/jenkins-keyring.asc https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key
echo "deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" \
  > /etc/apt/sources.list.d/jenkins.list
apt-get update
apt-get install -y jenkins

# Kaggle CLI (system-wide so the jenkins user has it)
pip3 install --break-system-packages kaggle

usermod -aG docker jenkins
usermod -aG docker ubuntu
systemctl enable --now docker
systemctl enable jenkins
systemctl restart jenkins
echo "VM SETUP DONE"

#!/usr/bin/env bash
set -euo pipefail

cluster="${AWS_ECS_CLUSTER:-velov-${B}}"
service="${AWS_ECS_SERVICE:-api}"

task_arn=$(aws ecs list-tasks \
  --cluster "$cluster" \
  --service-name "$service" \
  --desired-status RUNNING \
  --query 'taskArns[0]' \
  --output text)

if [[ -z "$task_arn" || "$task_arn" == "None" ]]; then
  echo "Aucune tâche ECS en cours d'exécution" >&2
  exit 1
fi

interface_id=$(aws ecs describe-tasks \
  --cluster "$cluster" \
  --tasks "$task_arn" \
  --query 'tasks[0].attachments[0].details[?name==`networkInterfaceId`].value | [0]' \
  --output text)

aws ec2 describe-network-interfaces \
  --network-interface-ids "$interface_id" \
  --query 'NetworkInterfaces[0].Association.PublicIp' \
  --output text

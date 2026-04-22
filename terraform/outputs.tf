output "dashboard_name" {
  description = "CloudWatch dashboard name."
  value       = aws_cloudwatch_dashboard.main.dashboard_name
}

output "sns_topic_arn" {
  description = "SNS topic used by CloudWatch alarms."
  value       = aws_sns_topic.alarms.arn
}

output "training_ec2_instance_id" {
  description = "Resolved training EC2 instance ID."
  value       = data.aws_instance.training.id
}

output "training_security_group_id" {
  description = "Resolved training EC2 security group ID."
  value       = data.aws_security_group.training.id
}

output "streamlit_dashboard_url_hint" {
  description = "Use the training EC2 public IP with this port after starting Streamlit."
  value       = "http://<training-ec2-public-ip>:8501"
}

module.exports = {
  apps: [{
    name: 'label-studio-ml-backend',
    script: './start_ml_backend.sh',
    cwd: '/home/ubuntu/label-studio-ml-backend/label_studio_ml/examples',
    interpreter: '/bin/bash',
    instances: 1,
    autorestart: true,
    watch: false,
    max_memory_restart: '1G',
    env: {
      NODE_ENV: 'production',
      LABEL_STUDIO_HOST: 'http://3.218.184.27',
      LABEL_STUDIO_ACCESS_TOKEN: '4f5135a4ac068989f553330d74273dec33e78d18',
      LABEL_STUDIO_URL: 'http://3.218.184.27',
      LABEL_STUDIO_API_KEY: '4f5135a4ac068989f553330d74273dec33e78d18',
      LABEL_STUDIO_ML_BACKEND_V2_API_KEY: '4f5135a4ac068989f553330d74273dec33e78d18',
      REDIS_LOCATION: 'redis://172.31.89.216:6379/0'
    },
    error_file: '/home/ubuntu/logs/ml-backend-error.log',
    out_file: '/home/ubuntu/logs/ml-backend-out.log',
    log_file: '/home/ubuntu/logs/ml-backend-combined.log',
    time: true,
    log_date_format: 'YYYY-MM-DD HH:mm:ss Z',
    merge_logs: true,
    kill_timeout: 3000,
    listen_timeout: 3000,
    restart_delay: 1000,
    max_restarts: 5,
    min_uptime: '10s'
  }]
};

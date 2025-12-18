package sign2travel.sign2travel_backend.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
import org.springframework.stereotype.Service;
import sign2travel.sign2travel_backend.config.PythonConfig;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.*;
import java.util.concurrent.locks.ReentrantLock;

@Service
public class PythonAiService {

    private final PythonConfig pythonConfig;
    private final ObjectMapper objectMapper;

    private Process pythonProcess;
    private BufferedWriter writer;
    private BufferedReader reader;

    private final ReentrantLock ioLock = new ReentrantLock();

    // readLine() timeout 처리를 위해 별도 스레드에서 읽기
    private final ExecutorService readExecutor = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "python-worker-readline");
        t.setDaemon(true);
        return t;
    });

    public PythonAiService(PythonConfig pythonConfig, ObjectMapper objectMapper) {
        this.pythonConfig = pythonConfig;
        this.objectMapper = objectMapper;
    }

    @PostConstruct
    public void init() {
        startWorker();
    }

    private void startWorker() {
        try {
            String exec = pythonConfig.getExec();
            String workerPath = pythonConfig.getWorkerPath();

            File workingDir = new File(".");
            System.out.println("[PythonAiService] =====================================");
            System.out.println("[PythonAiService] Working dir = " + workingDir.getAbsolutePath());
            System.out.println("[PythonAiService] Exec        = " + exec);
            System.out.println("[PythonAiService] WorkerPath  = " + workerPath);
            System.out.println("[PythonAiService] TimeoutMs   = " + pythonConfig.getTimeoutMs());
            System.out.println("[PythonAiService] =====================================");

            ProcessBuilder builder = new ProcessBuilder(exec, workerPath);
            builder.directory(workingDir);

            this.pythonProcess = builder.start();

            this.writer = new BufferedWriter(
                    new OutputStreamWriter(pythonProcess.getOutputStream(), StandardCharsets.UTF_8));
            this.reader = new BufferedReader(
                    new InputStreamReader(pythonProcess.getInputStream(), StandardCharsets.UTF_8));

            // stderr 로그 별도 출력 (daemon)
            Thread errThread = new Thread(() -> {
                try (BufferedReader errReader = new BufferedReader(
                        new InputStreamReader(pythonProcess.getErrorStream(), StandardCharsets.UTF_8))) {
                    String line;
                    while ((line = errReader.readLine()) != null) {
                        System.err.println("[PYTHON] " + line);
                    }
                } catch (IOException e) {
                    System.err.println("[PythonAiService] stderr reader stopped: " + e.getMessage());
                }
            }, "python-worker-stderr");
            errThread.setDaemon(true);
            errThread.start();

            System.out.println("✅ Python AI Worker started.");
        } catch (IOException e) {
            throw new RuntimeException("Failed to start Python AI worker", e);
        }
    }

    private void stopWorkerQuietly() {
        try { if (writer != null) writer.close(); } catch (Exception ignored) {}
        try { if (reader != null) reader.close(); } catch (Exception ignored) {}
        try {
            if (pythonProcess != null) {
                pythonProcess.destroy();
                pythonProcess.destroyForcibly();
            }
        } catch (Exception ignored) {}

        writer = null;
        reader = null;
        pythonProcess = null;
    }

    private void restartWorker() {
        stopWorkerQuietly();
        startWorker();
    }

    public Map<String, Object> send(String taskType, Map<String, Object> data) {
        ioLock.lock();
        try {
            if (pythonProcess == null || !pythonProcess.isAlive()) {
                restartWorker();
            }

            String requestId = UUID.randomUUID().toString();

            Map<String, Object> request = Map.of(
                    "requestId", requestId,
                    "type", taskType,
                    "data", data
            );

            String json = objectMapper.writeValueAsString(request);
            writer.write(json);
            writer.newLine();
            writer.flush();

            int timeoutMs = pythonConfig.getTimeoutMs();
            if (timeoutMs <= 0) timeoutMs = 120_000;

            Future<String> future = readExecutor.submit(() -> reader.readLine());

            String line;
            try {
                line = future.get(timeoutMs, TimeUnit.MILLISECONDS);
            } catch (TimeoutException te) {
                future.cancel(true);
                restartWorker();
                throw new RuntimeException("Python worker timeout (" + timeoutMs + "ms) for task=" + taskType, te);
            }

            if (line == null) {
                restartWorker();
                throw new RuntimeException("Python worker process terminated unexpectedly");
            }

            @SuppressWarnings("unchecked")
            Map<String, Object> response = objectMapper.readValue(line, Map.class);
            return response;

        } catch (Exception e) {
            restartWorker();
            throw new RuntimeException("Error communicating with Python worker", e);
        } finally {
            ioLock.unlock();
        }
    }

    @PreDestroy
    public void cleanup() {
        stopWorkerQuietly();
        readExecutor.shutdownNow();
    }
}

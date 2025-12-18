package sign2travel.sign2travel_backend.controller;

import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import sign2travel.sign2travel_backend.service.PythonAiService;

import java.util.Map;

@RestController
@RequestMapping("/api/v1/health")
public class HealthController {

    private final PythonAiService pythonAiService;

    public HealthController(PythonAiService pythonAiService) {
        this.pythonAiService = pythonAiService;
    }

    @GetMapping
    public ResponseEntity<Map<String, Object>> health() {
        Map<String, Object> pythonRes;
        try {
            pythonRes = pythonAiService.send("ping", Map.of());
        } catch (Exception e) {
            pythonRes = Map.of(
                    "success", false,
                    "error", e.getMessage()
            );
        }

        Map<String, Object> res = Map.of(
                "spring", "UP",
                "python", pythonRes
        );

        return ResponseEntity.ok(res);
    }
}
